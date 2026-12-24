// include/saguaro/platform/give_back.hpp - shared-mode-134 S3: DeepSeek's store rule (grow while 8 GiB free, give back
// under 4, a chunk a tick at memory PSI >= 10) for every engine's RAM tier; pure, the engine does the giving.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <istream>
#include <optional>
#include <string>

#include "saguaro/platform/host_ram.hpp"

namespace maya::platform::give_back {

struct Reading {
    std::optional<uint64_t> avail;   ///< bytes free for this process (MemAvailable, a cgroup's room); none: unknown
    std::optional<double> psi10;     ///< /proc/pressure/memory `some avg10` (percent); none: no PSI here
};

struct Rule {
    uint64_t floor_free = 4ull << 30;   ///< give back while less than this is free (DS4_STORE_FLOOR_GB's 4)
    uint64_t grow_free = 8ull << 30;    ///< grow only while this much stays free beside a chunk (DS4_STORE_GROW_GB's 8)
    double psi_high = 10.0;             ///< `some avg10` at or over this: a chunk back a tick (0: PSI not used)
    uint64_t min_held = 0;              ///< never give back below this (the engine's core: what it cannot run without)
};

struct Step {
    uint64_t give = 0;      ///< bytes to give back now, whole chunks, at most held - min_held
    bool grow_ok = false;   ///< a new chunk may be taken
};

/// One tick's decision for a tier holding `held` bytes in chunks of `chunk` bytes. An unknown free reading holds.
inline Step decide(const Reading& r, const Rule& u, uint64_t held, uint64_t chunk) {
    Step s;
    if (!r.avail || chunk == 0) return s;
    const uint64_t av = *r.avail;
    uint64_t want = av < u.floor_free ? u.floor_free - av : 0;
    if (u.psi_high > 0 && r.psi10 && *r.psi10 >= u.psi_high) want = std::max(want, chunk);
    if (want == 0) {
        s.grow_ok = av >= u.grow_free && av - u.grow_free >= chunk;
        return s;
    }
    const uint64_t room = held > u.min_held ? held - u.min_held : 0;
    const uint64_t chunks = std::min((want + chunk - 1) / chunk, room / chunk);
    s.give = chunks * chunk;
    return s;
}

/// `MemAvailable:` of /proc/meminfo, in bytes.
inline std::optional<uint64_t> mem_available(std::istream& in) {
    std::string line;
    while (std::getline(in, line)) {
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kb) == 1) return (uint64_t) kb * 1024;
    }
    return std::nullopt;
}

/// `some avg10=` of /proc/pressure/memory.
inline std::optional<double> psi_some10(std::istream& in) {
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("some", 0) != 0) continue;
        const size_t at = line.find("avg10=");
        double v = 0.0;
        if (at == std::string::npos || std::sscanf(line.c_str() + at + 6, "%lf", &v) != 1) return std::nullopt;
        return v;
    }
    return std::nullopt;
}

/// A cgroup v2's room: memory.max less memory.current; none where unlimited ("max") or unreadable.
inline std::optional<uint64_t> cgroup_room(const std::string& max_s, const std::string& cur_s) {
    unsigned long long mx = 0, cur = 0;
    if (max_s.rfind("max", 0) == 0 || std::sscanf(max_s.c_str(), "%llu", &mx) != 1 ||
        std::sscanf(cur_s.c_str(), "%llu", &cur) != 1)
        return std::nullopt;
    return mx > cur ? (uint64_t) (mx - cur) : 0;
}

/// This machine now (Linux; elsewhere nothing is known and decide() holds).
inline Reading read_now() {
    Reading r;
#if defined(__linux__)
    if (std::ifstream f("/proc/meminfo"); f) r.avail = mem_available(f);
    if (std::ifstream f("/proc/pressure/memory"); f) r.psi10 = psi_some10(f);
    // (port-cgroup-free-mem: the room under this group's limits and those of each ancestor - v2 and v1, not only
    // the mount's top group - caps what this process may use; host_ram.hpp is the one helper every reader goes through)
    if (const auto room = cgroup_headroom_bytes(); room && (!r.avail || *room < *r.avail)) r.avail = room;
#endif
    return r;
}

}  // namespace maya::platform::give_back
