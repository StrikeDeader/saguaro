// runtime/mem/host_signals.hpp - the host readings the `pressure` thread adds for rocm-pressure-swap:
// the kernel's swap-out counter and, on amdgpu hosts, the GTT (TTM-backed) bytes every card holds.
//
// Both are Linux files read as text; every reader takes its path or root so the CPU test points it at a
// fake tree (no /proc, no card needed). Unreadable is nullopt, never zero (pressure.hpp's rule).
//   * /proc/vmstat "pswpout N" - pages swapped out since boot (x the page size = bytes);
//   * /sys/class/drm/card<N>/device/mem_info_gtt_used - amdgpu's GTT bytes in use on that card, every
//     process's (the TTM limit is global: the desktop's iGPU and the engine's card draw on one budget).
//     The per-card files are summed once per device (cardN-<connector> entries are skipped).
#pragma once

#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace saguaro::mem {

// One "key value" line of /proc/vmstat. nullopt when the key is absent or its value malformed.
inline std::optional<uint64_t> parse_vmstat_counter(std::string_view text, std::string_view key) {
    size_t at = 0;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string_view::npos) end = text.size();
        const std::string_view line = text.substr(at, end - at);
        at = end + 1;
        if (line.size() <= key.size() || line.substr(0, key.size()) != key || line[key.size()] != ' ') continue;
        uint64_t v = 0;
        size_t i = key.size();
        while (i < line.size() && line[i] == ' ') ++i;
        if (i == line.size()) return std::nullopt;
        for (; i < line.size(); ++i) {
            if (!std::isdigit(static_cast<unsigned char>(line[i]))) return std::nullopt;
            if (v > (UINT64_MAX - 9) / 10) return std::nullopt;
            v = v * 10 + static_cast<uint64_t>(line[i] - '0');
        }
        return v;
    }
    return std::nullopt;
}

inline uint64_t host_page_bytes() {
#if defined(__linux__)
    const long ps = sysconf(_SC_PAGESIZE);
    return ps > 0 ? static_cast<uint64_t>(ps) : 4096;
#else
    return 4096;
#endif
}

inline std::optional<std::string> read_text_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) return std::nullopt;
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// pswpout x the page size: the bytes the kernel has swapped out since boot. `page` 0: the host's page.
inline std::optional<uint64_t> read_swap_out_bytes(const std::string& vmstat_path = "/proc/vmstat",
                                                   uint64_t page = 0) {
    const auto text = read_text_file(vmstat_path);
    if (!text) return std::nullopt;
    const auto pages = parse_vmstat_counter(*text, "pswpout");
    if (!pages) return std::nullopt;
    if (page == 0) page = host_page_bytes();
    if (*pages > UINT64_MAX / page) return std::nullopt;
    return *pages * page;
}

// p40-g1: /proc/pressure/memory's "some ... total=N" - microseconds some task stalled on memory since boot.
// The `pressure` thread measures its PSI share from this counter over its own beats, so the stalls of the
// engine's own load (which "avg10" still averages for tens of seconds after it) never read as pressure.
inline std::optional<uint64_t> parse_psi_some_total_us(std::string_view text) {
    size_t at = 0;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string_view::npos) end = text.size();
        const std::string_view line = text.substr(at, end - at);
        at = end + 1;
        if (line.substr(0, 5) != "some ") continue;
        const size_t k = line.find(" total=");
        if (k == std::string_view::npos) return std::nullopt;
        uint64_t v = 0;
        size_t i = k + 7;
        if (i == line.size()) return std::nullopt;
        for (; i < line.size() && line[i] != ' '; ++i) {
            if (!std::isdigit(static_cast<unsigned char>(line[i]))) return std::nullopt;
            if (v > (UINT64_MAX - 9) / 10) return std::nullopt;
            v = v * 10 + static_cast<uint64_t>(line[i] - '0');
        }
        return v;
    }
    return std::nullopt;
}

inline std::optional<uint64_t> read_psi_some_total_us(const std::string& path = "/proc/pressure/memory") {
    const auto text = read_text_file(path);
    if (!text) return std::nullopt;
    return parse_psi_some_total_us(*text);
}

// A sysfs number file ("123\n"). nullopt when absent or malformed.
inline std::optional<uint64_t> parse_sysfs_uint(const std::string& text) {
    uint64_t v = 0;
    bool any = false;
    for (char c : text) {
        if (c == '\n' || c == ' ' || c == '\t') {
            if (any) break;
            continue;
        }
        if (!std::isdigit(static_cast<unsigned char>(c))) return std::nullopt;
        if (v > (UINT64_MAX - 9) / 10) return std::nullopt;
        v = v * 10 + static_cast<uint64_t>(c - '0');
        any = true;
    }
    if (!any) return std::nullopt;
    return v;
}

struct GttFigures {
    uint64_t used = 0;    // the sum of mem_info_gtt_used over the amdgpu cards
    uint64_t total = 0;   // the sum of mem_info_gtt_total (each card's GTT domain size)
    int cards = 0;        // the cards that answered
};

// The amdgpu cards' GTT figures under `drm_root` (/sys/class/drm). nullopt when no card answers (not an
// amdgpu host, or the files unreadable).
inline std::optional<GttFigures> read_amdgpu_gtt(const std::string& drm_root = "/sys/class/drm") {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::directory_iterator it(drm_root, ec);
    if (ec) return std::nullopt;
    GttFigures g;
    std::set<std::string> seen;
    for (const fs::directory_entry& e : it) {
        const std::string name = e.path().filename().string();
        if (name.size() < 5 || name.compare(0, 4, "card") != 0) continue;
        bool digits = true;
        for (size_t i = 4; i < name.size(); ++i) digits = digits && std::isdigit(static_cast<unsigned char>(name[i]));
        if (!digits) continue;   // cardN-DP-1 and the like: connectors, not devices
        const fs::path dev = e.path() / "device";
        std::error_code ec2;
        const fs::path canon = fs::weakly_canonical(dev, ec2);
        const std::string key = ec2 ? dev.string() : canon.string();
        if (!seen.insert(key).second) continue;
        const auto used_txt = read_text_file((dev / "mem_info_gtt_used").string());
        if (!used_txt) continue;
        const auto used = parse_sysfs_uint(*used_txt);
        if (!used) continue;
        g.used += *used;
        if (const auto t = read_text_file((dev / "mem_info_gtt_total").string()))
            if (const auto tv = parse_sysfs_uint(*t)) g.total += *tv;
        ++g.cards;
    }
    if (g.cards == 0) return std::nullopt;
    return g;
}

}  // namespace saguaro::mem
