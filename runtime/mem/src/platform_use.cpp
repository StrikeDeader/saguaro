// runtime/mem/src/platform_use.cpp - the MEM-3 source per platform (ARCH 5.1's table; p2-reconcile).
// The parsers are pure over the file text (the CPU test feeds them fixtures); the readers open the
// real files. Windows / Apple paths are #ifdef-guarded (ARCH 14: the platform layer).
#include "saguaro/mem/platform_use.hpp"

#include <fstream>
#include <sstream>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>   // GetProcessMemoryInfo (the working set); the Windows target links psapi
#elif defined(__APPLE__)
#include "platform/mac/mac_memory.hpp"   // MU-5: the one TASK_VM_INFO reader (mac_task_memory)
#endif

namespace saguaro::mem {
namespace {

// The value of one "Key[: ]  12345 kB" line, in bytes; false when no line carries the key.
// /proc/self/status writes "VmRSS:\t  12345 kB" (colon after the key); the smaps family writes
// "Rss: 12345 kB" - both shapes parse here: the key, a delimiter (':' or whitespace - so "VmPin"
// never matches a longer name), the number, the trailing " kB" ignored. The kernel writes kB.
bool key_value_kb(std::string_view text, std::string_view key, uint64_t* out) {
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t nl = text.find('\n', pos);
        std::string_view line = text.substr(pos, (nl == std::string_view::npos ? text.size() : nl) - pos);
        pos = (nl == std::string_view::npos) ? text.size() : nl + 1;
        size_t i = line.find_first_not_of(" \t\r");
        if (i == std::string_view::npos) continue;
        line = line.substr(i);
        if (!line.starts_with(key)) continue;
        line.remove_prefix(key.size());
        if (!line.empty() && line[0] != ':' && line[0] != ' ' && line[0] != '\t' && line[0] != '\r') continue;
        if (line.starts_with(":")) line.remove_prefix(1);
        const size_t j = line.find_first_not_of(" \t");
        if (j == std::string_view::npos) continue;
        line = line.substr(j);
        uint64_t v = 0;
        bool any = false;
        while (!line.empty() && line[0] >= '0' && line[0] <= '9') {
            v = v * 10 + static_cast<uint64_t>(line[0] - '0');
            line.remove_prefix(1);
            any = true;
        }
        if (!any) continue;
        *out = v * 1024;
        return true;
    }
    return false;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

}  // namespace

ProcStatusFigures parse_proc_status(std::string_view text) {
    ProcStatusFigures f;
    if (!key_value_kb(text, "VmRSS", &f.rss)) return f;   // no VmRSS: the host figure is unknown
    f.valid = true;
    uint64_t vm_pin = 0, vm_lck = 0;
    key_value_kb(text, "VmPin", &vm_pin);
    key_value_kb(text, "VmLck", &vm_lck);
    f.pinned = vm_pin + vm_lck;   // RSS already counts these pages; the figure rides along (ARCH 5.1)
    return f;
}

SmapsRollupFigures parse_smaps_rollup(std::string_view text) {
    SmapsRollupFigures f;
    if (!key_value_kb(text, "Rss", &f.rss)) return f;
    f.valid = true;
    key_value_kb(text, "Private_Dirty", &f.private_dirty);
    return f;
}

ProcStatusFigures read_proc_status(const std::string& path) {
    return parse_proc_status(read_file(path));
}

SmapsRollupFigures read_smaps_rollup(const std::string& path) {
    return parse_smaps_rollup(read_file(path));
}

HostUse read_host_use() {
    HostUse u;
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)) != 0) {
        u.rss = pmc.WorkingSetSize;   // the working set; the pinned figure is unknown on Windows
        u.valid = true;
        u.source = "working-set";
    }
#elif defined(__APPLE__)
    MacProcessMemory pm;
    if (mac_task_memory(pm)) {
        u.footprint = pm.footprint;   // the one figure (MEM-3: never RSS + Metal)
        u.footprint_valid = true;
        u.valid = true;
        u.source = "task_info";
    }
#else
    const ProcStatusFigures st = read_proc_status();
    if (st.valid) {
        u.rss = st.rss;
        u.pinned = st.pinned;
        u.valid = true;
        u.source = "proc-status";
    }
    const SmapsRollupFigures sm = read_smaps_rollup();
    if (sm.valid) {
        u.private_dirty = sm.private_dirty;
        u.private_dirty_valid = true;
    }
#endif
    return u;
}

bool ApproxDeviceUse::baseline(int dev) {
    uint64_t used_now = 0;
    if (!used(dev, &used_now)) return false;
    baseline_[dev] = used_now;
    return true;
}

bool ApproxDeviceUse::baselined(int dev) const { return baseline_.count(dev) > 0; }

bool ApproxDeviceUse::used(int dev, uint64_t* bytes) const {
    if (bytes == nullptr) return false;
    size_t free_b = 0, total_b = 0;
    if (backend_.mem_get_info(dev, &free_b, &total_b) != BackendError::ok) return false;
    *bytes = total_b - free_b;
    return true;
}

bool ApproxDeviceUse::figure(int dev, uint64_t* bytes) const {
    if (bytes == nullptr) return false;
    const auto it = baseline_.find(dev);
    if (it == baseline_.end()) return false;
    uint64_t now = 0;
    if (!used(dev, &now)) return false;
    *bytes = now > it->second ? now - it->second : 0;   // a foreign free can shrink it: clamp at 0
    return true;
}

}  // namespace saguaro::mem