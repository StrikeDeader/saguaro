// src/platform/host_telemetry.cpp - the host-memory telemetry and the disk/IO probes (P4 item 1's eighth unit,
// PLAN-p4-unit-8; the map's M2 remainders, R18 + R19): generate.cpp's anonymous-namespace region moved here
// (include/saguaro_qfn/platform/host_telemetry.hpp).  CPU only: no model, no GPU, no device - the /proc and sysfs reads,
// the two env reads (SAGUARO_SSD_GBPS, CUDA_LAUNCH_BLOCKING) and the stdio are the whole of it.  The bodies are the
// moved ones, verbatim; the three that were `static` (ram_note, file_tier_activity, disk_wait_thread_count) lose the
// keyword for the external linkage the header's declarations carry (REPORT-p4-unit-8.md lists every rewritten line).

#include "saguaro_qfn/platform/host_telemetry.hpp"

#include "saguaro_qfn/core/conversation_memory.hpp"   // strata::core::memory_source_name (ram_note)
#include "saguaro_qfn/core/progress.hpp"              // strata::core::Progress, progress(), progress_now_ms() (stage_text)
#include "platform/mac/mac_memory.hpp"        // saguaro::mem::mac_process_memory / mac_host_memory (the __APPLE__ arms)

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>   // PROCESS_MEMORY_COUNTERS, K32GetProcessMemoryInfo
#else
#include <sys/stat.h>   // ::stat, struct stat (on_rotational_disk)
#if !defined(__APPLE__)   // major() / minor(): <sys/types.h> on macOS
#include <sys/sysmacros.h>
#endif
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <system_error>

namespace strata::platform {

std::string ram_note(const std::optional<strata::core::HostMemoryReading>& mem) {
    if (!mem) return "RAM telemetry unavailable";
    return std::to_string(mem->available >> 20) + " MiB available, source " + strata::core::memory_source_name(mem->source);
}

MemSample mem_sample() {
    MemSample m;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        m.faults = pmc.PageFaultCount;
        m.rss_mib = pmc.WorkingSetSize >> 20;
        m.commit_mib = pmc.PagefileUsage >> 20;
    }
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) m.avail_mib = ms.ullAvailPhys >> 20;
#else
    if (std::FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[4096];
        const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        std::fclose(f);
        const char* s = std::strrchr(buf, ')');   // fields after the command name: 3 state ... 12 majflt
        for (int field = 2; s && field < 12; ++field) s = std::strchr(s + 1, ' ');
        if (s) m.faults = std::strtoull(s + 1, nullptr, 10);
    }
    auto kb = [](const char* path, const char* key) -> unsigned long long {
        unsigned long long v = 0;
        if (std::FILE* f = std::fopen(path, "r")) {
            char line[256];
            const size_t kl = std::strlen(key);
            while (std::fgets(line, sizeof line, f))
                if (std::strncmp(line, key, kl) == 0) { v = std::strtoull(line + kl, nullptr, 10); break; }
            std::fclose(f);
        }
        return v;
    };
    m.rss_mib = kb("/proc/self/status", "VmRSS:") >> 10;
    m.commit_mib = kb("/proc/self/status", "VmSwap:") >> 10;
    m.avail_mib = kb("/proc/meminfo", "MemAvailable:") >> 10;
#if defined(__APPLE__)
    // no /proc: the task's VM info (resident, and its compressed/swapped pages as "swap"), rusage, host VM counters
    if (saguaro::mem::MacProcessMemory pm; saguaro::mem::mac_process_memory(pm)) {
        m.faults = pm.major_faults;
        m.rss_mib = pm.resident >> 20;
        m.commit_mib = pm.compressed >> 20;
    }
    if (saguaro::mem::MacHostMemory hm; saguaro::mem::mac_host_memory(hm)) m.avail_mib = hm.available >> 20;
#endif
#endif
    return m;
}

uint64_t file_tier_activity() {
#if defined(__linux__)
    uint64_t total = 0;
    if (FILE* f = std::fopen("/proc/self/stat", "r")) {
        char buf[1024] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
        std::fclose(f);
        const char* p = std::strrchr(buf, ')');
        if (p != nullptr && n > 0) {
            // after "(comm)": state ppid pgrp session tty tpgid flags minflt cminflt majflt
            unsigned long long majflt = 0;
            if (std::sscanf(p + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %llu", &majflt) == 1) total += majflt;
        }
    }
    if (FILE* f = std::fopen("/proc/self/io", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            unsigned long long v = 0;
            if (std::sscanf(line, "read_bytes: %llu", &v) == 1) total += v >> 20;   // MiB
        }
        std::fclose(f);
    }
    return total;
#elif defined(_WIN32)
    // #1984 #1971: Windows had no measure here, so a prompt waiting on mapped-file page-ins never got the I/O allowance.
    // Bytes read (MiB) plus page faults / 8 (Windows counts soft faults too; a stuck engine makes almost none).
    uint64_t total = 0;
    IO_COUNTERS io{};
    if (GetProcessIoCounters(GetCurrentProcess(), &io)) total += io.ReadTransferCount >> 20;
    PROCESS_MEMORY_COUNTERS pmc{};
    // >> 3, not >> 6: a host that pages hard reads from the pagefile at ~200 faults a second (#2049: 190/s, one
    // thread waiting on one page at a time), which at >> 6 is 3 a second and never counted as busy
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) total += pmc.PageFaultCount >> 3;
    return total;
#elif defined(__APPLE__)
    // major faults (the mapped model) and block reads (the Metal expert stream's preads that reach the SSD)
    saguaro::mem::MacProcessMemory pm;
    if (!saguaro::mem::mac_process_memory(pm)) return 0;
    return pm.major_faults + pm.reads;
#else
    return 0;
#endif
}

uint64_t disk_wait_thread_count() {
#if defined(__linux__)
    uint64_t waiting = 0;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        std::ifstream st(e.path() / "stat");
        std::string line;
        std::getline(st, line);
        const size_t rp = line.rfind(')');
        if (rp == std::string::npos || rp + 2 >= line.size() || line[rp + 2] != 'D') continue;
        ++waiting;
    }
    return waiting;
#else
    return 0;
#endif
}

std::string stage_text() {
    const strata::core::Progress& p = strata::core::progress();
    std::string s = std::string(p.where.load()) + " " + std::to_string((long long) p.detail.load());
    if (const int64_t c = p.chunk.load(); c >= 0) s += " of the prompt chunk from token " + std::to_string((long long) c);
    // B1: which wait the thread stopped at, and for how long - the batched chunk's finish crosses several waits
    // that look identical from the outside (a successor stage's future, a hand-off event, the decode-turn gate,
    // the queue's drain); the one being parked in now is the one to name.
    if (const char* w = p.waiting.load(); w != nullptr)
        s += std::string(" - waiting on ") + w + " for " +
             std::to_string((long long) (strata::core::progress_now_ms() - p.waiting_since_ms.load())) + " ms";
    return s;
}

#if !defined(_WIN32)
int on_rotational_disk(const std::string& path, std::string& dev) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) return -1;
    char sys[64];
    std::snprintf(sys, sizeof sys, "/sys/dev/block/%u:%u", (unsigned) major(st.st_dev), (unsigned) minor(st.st_dev));
    std::error_code ec;
    std::filesystem::path p = std::filesystem::canonical(sys, ec);
    for (int up = 0; !ec && up < 2; ++up, p = p.parent_path()) {   // a partition has its disk's queue
        std::ifstream q(p / "queue" / "rotational");
        int r = -1;
        if (q >> r) {
            dev = p.filename().string();
            return r;
        }
    }
    return -1;
}

void disk_wait_threads(std::FILE* f) {
    std::map<std::string, int> where;
    int waiting = 0, threads = 0;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        ++threads;
        std::ifstream st(e.path() / "stat");
        std::string line;
        std::getline(st, line);
        const size_t rp = line.rfind(')');
        if (rp == std::string::npos || rp + 2 >= line.size() || line[rp + 2] != 'D') continue;
        ++waiting;
        std::ifstream w(e.path() / "wchan");
        std::string wc;
        std::getline(w, wc);
        ++where[wc.empty() || wc == "0" ? "?" : wc];
    }
    if (threads == 0) return;
    std::string list;
    for (const auto& [name, n] : where) list += (list.empty() ? " (" : ", ") + name + " x" + std::to_string(n);
    if (!list.empty()) list += ")";
    std::fprintf(f, "  threads waiting on the disk (state D): %d of %d%s%s\n", waiting, threads, list.c_str(),
                 waiting > 0 ? " - the engine is waiting for the drive: a rotational or failing disk with the "
                               "n-gram table read from it (#605: --ple-io ram locks the table in RAM; --ple-io "
                               "auto keeps it direct when the table does not fit the RAM), or a drive too slow "
                               "for the reads asked of it" : "");
}
#endif

double drive_read_gbps(const std::string& path, std::string& why) {
    if (const char* e = std::getenv("SAGUARO_SSD_GBPS"); e != nullptr && std::atof(e) > 0.0) {
        why = "SAGUARO_SSD_GBPS";
        return std::atof(e);
    }
#if !defined(_WIN32)
    std::string dev;
    const int rot = on_rotational_disk(path, dev);
    if (rot == 1) { why = dev + " is a rotational disk"; return 0.15; }
    if (rot == 0 && dev.rfind("nvme", 0) == 0) { why = dev + " is NVMe"; return 2.5; }
    if (rot == 0) { why = dev + " is a SATA-class SSD (assumed)"; return 0.45; }
#endif
    why = "assumed";
    return 1.5;
}

bool launch_blocking() {
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)
    return false;
#else
    const char* v = std::getenv("CUDA_LAUNCH_BLOCKING");
    return v != nullptr && std::atoi(v) != 0;
#endif
}

}  // namespace strata::platform
