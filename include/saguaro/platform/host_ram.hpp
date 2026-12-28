// include/saguaro/platform/host_ram.hpp - the one RAM helper for the src/ engines' decisions: the free RAM a
// container or a systemd slice may actually use (port-cgroup-free-mem, Basalt PR 1670 / 8a16349bb + f61c39009's
// idea, our reading).  Every RAM reading these engines size a tier, a pool or a budget from takes
// min(host figure, the room under the cgroup limits), so a 1.3.5-style start OOM cannot come back as "the box has
// 128 GB free, the container has an 8 GB limit".  The engines/qfn tree's strata::core::host_available_memory is
// the reference implementation; this is the src/ tree's, and tools/host_mem.py is saguaro.py's.
//
// The room is the smallest saturating (limit - usage) over this process's cgroup and each of its ancestors
// visible under the mount:
//   * cgroup v2: memory.max less memory.current.  `credit_file_cache` adds back the reclaimable file cache of
//     memory.stat's `file` counter, less its file_dirty and file_writeback pages, never more than memory.current -
//     the kernel gives that back at the limit before it kills anything (the engines that size a RAM tier from the
//     page cache credit it; a reader that wants the bare memory.max - memory.current keeps it false).
//   * cgroup v1: <root>/memory/<group>'s memory.limit_in_bytes less memory.usage_in_bytes, a limit at or above
//     2^62 being the kernel's "unlimited" (rounded to the page size).  No cache credit on v1.
// A v2 line ("0::/path") wins over a v1 line: on a hybrid mount the unified hierarchy is the real one.
//
// nullopt - a host, or a container whose limits are not visible: no cgroup file, no mount, no group directory,
// "max" or an unparsable limit at every level.  A limit file that exists but cannot be parsed is skipped, not
// fatal: the readers here have always skipped what they cannot read, and one broken file must not turn a start
// into an "unknown RAM" fallback (engines/qfn's sample_host_memory fails closed instead; that is that tree's
// rule, kept there).  Not a reservation: other writers can take the room after the sample.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>

#if defined(__APPLE__)
#include "../../../runtime/mem/platform/mac/mac_memory.hpp"
#include "../../../runtime/mem/platform/mac_facts.hpp"
#endif

namespace maya::platform {

/// The files the reader looks at; the defaults are the real ones (the tests point them at a fixture directory).
struct RamProbePaths {
    std::string meminfo = "/proc/meminfo";
    std::string self_cgroup = "/proc/self/cgroup";
    std::string cgroup_root = "/sys/fs/cgroup";
};

namespace host_ram_detail {

/// A /proc/meminfo value in bytes (the kernel's lines are always kB); nullopt when the key is absent or
/// unreadable.
inline std::optional<uint64_t> meminfo_key_bytes(const std::string& path, const char* key) {
    std::ifstream f(path);
    if (!f) return std::nullopt;
    const std::string want = std::string(key) + ":";
    std::string line;
    while (std::getline(f, line)) {
        if (line.compare(0, want.size(), want) != 0) continue;
        const char* p = line.c_str() + want.size();
        char* end = nullptr;
        const unsigned long long kb = std::strtoull(p, &end, 10);
        if (end == p) continue;   // a malformed line: the key is unique in meminfo, so there is no other match
        if (kb > (std::numeric_limits<uint64_t>::max)() / 1024) return std::nullopt;
        return kb * 1024;
    }
    return std::nullopt;
}

/// memory.stat's `file`, less its dirty and writeback pages, never more than `current`; 0 without the file
/// (a missing or unparsable memory.stat gives no credit; it does not make the room unknown).
inline uint64_t file_cache_credit(const std::string& dir, uint64_t current) {
    std::ifstream stat(dir + "/memory.stat");
    if (!stat) return 0;
    uint64_t file = 0, dirty = 0, writeback = 0;
    std::string line;
    while (std::getline(stat, line)) {
        std::istringstream fields(line);
        std::string key;
        uint64_t value = 0;
        if (!(fields >> key >> value)) continue;
        if (key == "file") file = value;
        else if (key == "file_dirty") dirty = value;
        else if (key == "file_writeback") writeback = value;
    }
    uint64_t credit = std::min(file, current);
    credit = dirty >= credit ? 0 : credit - dirty;
    credit = writeback >= credit ? 0 : credit - writeback;
    return credit;
}

/// A control file's whole number; false when the file is absent or the content is not exactly that number
/// ("max" on v2 and the v1 near-2^63 sentinel are the callers' business - "max" simply fails to parse).
inline bool read_pure_number(const std::string& path, uint64_t& out) {
    std::ifstream f(path);
    std::string text;
    if (!f || !std::getline(f, text)) return false;
    size_t consumed = 0;
    try {
        out = std::stoull(text, &consumed);
    } catch (...) {
        return false;
    }
    return consumed == text.size();
}

/// One group's room on cgroup v2: memory.max less memory.current (the cache credit when asked); nullopt when
/// unlimited ("max"), missing or unparsable.
inline std::optional<uint64_t> group_room_v2(const std::string& dir, bool credit_file_cache) {
    uint64_t limit = 0, current = 0;
    if (!read_pure_number(dir + "/memory.max", limit) || !read_pure_number(dir + "/memory.current", current))
        return std::nullopt;
    const uint64_t usage = credit_file_cache ? current - file_cache_credit(dir, current) : current;
    return limit > usage ? limit - usage : 0;
}

/// One group's room on cgroup v1: memory.limit_in_bytes less memory.usage_in_bytes; nullopt when unlimited
/// (the kernel's near-2^62 figure), missing or unparsable.  No cache credit.
inline std::optional<uint64_t> group_room_v1(const std::string& dir) {
    uint64_t limit = 0, usage = 0;
    if (!read_pure_number(dir + "/memory.limit_in_bytes", limit) || limit >= (1ull << 62)) return std::nullopt;
    if (!read_pure_number(dir + "/memory.usage_in_bytes", usage)) return std::nullopt;
    return limit > usage ? limit - usage : 0;
}

/// The smallest room of `group` and each of its ancestors up to and including `root` (both inclusive), by
/// plain string parents; the caller has normalised and prefix-checked `group` against `root`.
template <class Room>
inline std::optional<uint64_t> walk_rooms(const std::string& group, const std::string& root, Room room) {
    std::optional<uint64_t> best;
    std::string dir = group;
    for (int depth = 0; depth < 64; ++depth) {
        if (depth != 0 && dir != root && dir.rfind(root + "/", 0) != 0) break;   // never leave the mount
        if (const auto r = room(dir); r && (!best || *r < *best)) best = *r;
        if (dir == root) break;
        const size_t sl = dir.find_last_of('/');
        if (sl == std::string::npos) break;
        dir = dir.substr(0, sl);
        if (dir.empty()) dir = "/";
    }
    return best;
}

/// The group's directory under the mount, normalised and checked to be the root or under it (a ".." in
/// /proc/self/cgroup must not walk out); empty when it cannot be resolved.  `group` may carry a leading
/// '/' (the v1 lines do) - it is relative to the mount either way.
inline std::string group_dir(const std::string& root, const std::string& group) {
    namespace fs = std::filesystem;
    std::string rel = group;
    while (!rel.empty() && rel.front() == '/') rel.erase(rel.begin());
    const fs::path dir = (fs::path(root) / rel).lexically_normal();
    const std::string s = dir.string();
    if (s != root && s.rfind(root + "/", 0) != 0) return std::string();
    return s;
}

}  // namespace host_ram_detail

/// `MemAvailable:` of a meminfo file, in bytes; nullopt when it cannot be read.
inline std::optional<uint64_t> meminfo_available_bytes(const std::string& meminfo) {
    return host_ram_detail::meminfo_key_bytes(meminfo, "MemAvailable");
}

/// `MemTotal:` of a meminfo file, in bytes; nullopt when it cannot be read.
inline std::optional<uint64_t> meminfo_total_bytes(const std::string& meminfo) {
    return host_ram_detail::meminfo_key_bytes(meminfo, "MemTotal");
}

/// The room under the memory limits of this process's cgroup and its ancestors (see the top of the file);
/// nullopt when no finite limit is visible.  Linux only: Windows and macOS have no cgroups.
inline std::optional<uint64_t> cgroup_headroom_bytes(const RamProbePaths& paths = {}, bool credit_file_cache = false) {
#if !defined(__linux__)
    (void) paths;
    (void) credit_file_cache;
    return std::nullopt;
#else
    std::ifstream groups(paths.self_cgroup);
    if (!groups) return std::nullopt;
    std::string line, v2_group, v1_group;
    bool have_v2 = false, have_v1 = false;
    while (std::getline(groups, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("0::/", 0) == 0) {
            if (!have_v2) { v2_group = line.substr(4); have_v2 = true; }
        } else {
            // v1: "N:controller[,controller]:/path" - the memory controller's own tree
            const size_t c1 = line.find(':');
            const size_t c2 = c1 == std::string::npos ? std::string::npos : line.find(':', c1 + 1);
            if (c2 == std::string::npos || c2 + 1 >= line.size()) continue;
            bool memory = false;
            for (size_t pos = c1 + 1; pos < c2;) {
                const size_t comma = line.find(',', pos);
                const size_t stop = comma == std::string::npos || comma > c2 ? c2 : comma;
                if (line.compare(pos, stop - pos, "memory") == 0) memory = true;
                if (comma == std::string::npos || comma > c2) break;
                pos = comma + 1;
            }
            if (memory && !have_v1) { v1_group = line.substr(c2 + 1); have_v1 = true; }
        }
    }
    const std::string root = std::filesystem::path(paths.cgroup_root).lexically_normal().string();
    if (have_v2) {
        const std::string dir = host_ram_detail::group_dir(root, v2_group);
        if (dir.empty()) return std::nullopt;
        return host_ram_detail::walk_rooms(dir, root, [&](const std::string& d) {
            return host_ram_detail::group_room_v2(d, credit_file_cache);
        });
    }
    if (have_v1) {
        const std::string mroot = root + "/memory";
        const std::string dir = host_ram_detail::group_dir(mroot, v1_group);
        if (dir.empty()) return std::nullopt;
        return host_ram_detail::walk_rooms(dir, mroot, [](const std::string& d) {
            return host_ram_detail::group_room_v1(d);
        });
    }
    return std::nullopt;
#endif
}

/// What a RAM decision reads: `host` (MemAvailable, plus whatever the engine already credits it, such as ZFS's
/// reclaimable ARC) capped by the cgroup room when a limit is visible.
inline uint64_t ram_under_cgroup_limits(uint64_t host, const RamProbePaths& paths = {},
                                        bool credit_file_cache = false) {
    const std::optional<uint64_t> room = cgroup_headroom_bytes(paths, credit_file_cache);
    return room && *room < host ? *room : host;
}

/// The host figure a decision reads: MemAvailable capped by the cgroup room; on macOS what it can give without
/// compressing or swapping (arena_avail, the Metal engine's own rule). nullopt when that is unreadable, and on Windows.
inline std::optional<uint64_t> host_ram_available_bytes(const RamProbePaths& paths = {},
                                                        bool credit_file_cache = false) {
#if defined(__APPLE__)
    if (paths.meminfo == RamProbePaths{}.meminfo) {   // (a test's own files are read as given)
        saguaro::mem::MacVmPages p;
        if (!saguaro::mem::mac_vm_pages(p)) return std::nullopt;
        const auto bytes = [&](uint64_t pages) { return (double) pages * (double) p.page; };
        return (uint64_t) saguaro::mem::arena_avail(bytes(p.free), bytes(p.purgeable), bytes(p.inactive), bytes(p.speculative),
                                                    bytes(p.file_backed));
    }
#endif
    const std::optional<uint64_t> avail = meminfo_available_bytes(paths.meminfo);
    if (!avail) return std::nullopt;
    return ram_under_cgroup_limits(*avail, paths, credit_file_cache);
}

/// What an engine sizes its host RAM from. Free RAM that cannot be read counts as kUnknownHostRam for every engine: a
/// careful size, not 0 and not "no limit". The caller says so (`known`).
inline constexpr uint64_t kUnknownHostRam = 4ull << 30;
struct HostRamFigure {
    uint64_t bytes = kUnknownHostRam;
    bool known = false;
};
inline HostRamFigure host_ram_to_size_from(const RamProbePaths& paths = {}) {
    if (const auto b = host_ram_available_bytes(paths)) return {*b, true};
    return {};
}

}  // namespace maya::platform