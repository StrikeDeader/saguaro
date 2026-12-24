// include/saguaro_qfn/platform/gpu_numa.hpp - SAGUARO_NUMA_CARD=1: the engine's own thread bound to the NUMA node of the
// card it drives (port of PolyStrata PR 607's GPU-node bind - MIT License, Copyright (c) the PolyStrata contributors,
// https://github.com/simplexai-labs/PolyStrata; their engine/src/poly/cpu_topology.hpp's decide_linux_numa_node and
// its helpers, minus the page-cache branch this tree has no stay_near to feed).
//
// On a multi-socket box the card's PCIe root hangs off one node: the CPU thread that drives and launches the card
// (and the threads it starts, which inherit its mask - the arena's loaders, the warm-ups, the driver's callbacks)
// reads and stages beside that node's memory instead of across the socket.  The decision below is pure - the sysfs
// readers, the PCI-bus lookups and the affinity call live in the engine (generate.cpp, platform/numa_cpus.cpp) -
// and every refusal here is a no-op bind: the switch off, one node, the process already held to one node by an
// external taskset/cpuset, the cards' nodes unknown or split across nodes, the node disallowed by Mems_allowed_list,
// or the node holding fewer CPUs than the bind needs.  Linux only; a single-node box never gets here.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>
#include <vector>

namespace strata::platform {

/// SAGUARO_NUMA_CARD: on only for exactly "1" (surrounding whitespace ignored); unset and every other value are off.
inline bool is_gpu_numa_card_on(const char* env) {
    if (env == nullptr) return false;
    const char* s = env;
    while (*s != '\0' && std::isspace(static_cast<unsigned char>(*s))) ++s;
    const char* e = s + std::strlen(s);
    while (e > s && std::isspace(static_cast<unsigned char>(*(e - 1)))) --e;
    return (e - s) == 1 && *s == '1';
}

/// A CUDA/HIP PCI bus id ("00000000:B8:00.0") in the form sysfs names the device ("0000:b8:00.0"): the domain cut to
/// four digits (longer domains keep their last four), lowercase hex, the function kept.  "" on anything malformed
/// (the shape is checked, not just trimmed: a bad id must read as unknown, never as another device's node).
inline std::string normalize_pci_sysfs_bdf(const char* bus_id) {
    if (bus_id == nullptr) return {};
    const char* start = bus_id;
    while (*start != '\0' && std::isspace(static_cast<unsigned char>(*start))) ++start;
    const char* end = start + std::strlen(start);
    while (end > start && std::isspace(static_cast<unsigned char>(*(end - 1)))) --end;
    if (start == end) return {};

    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };

    const char* c1 = nullptr;
    for (const char* p = start; p < end; ++p)
        if (*p == ':') { c1 = p; break; }
    if (c1 == nullptr) return {};
    const char* c2 = nullptr;
    for (const char* p = c1 + 1; p < end; ++p)
        if (*p == ':') { c2 = p; break; }
    if (c2 == nullptr) return {};
    const char* dot = nullptr;
    for (const char* p = c2 + 1; p < end; ++p)
        if (*p == '.') { dot = p; break; }
    if (dot == nullptr) return {};

    const size_t dom_len = static_cast<size_t>(c1 - start);
    const size_t bus_len = static_cast<size_t>(c2 - (c1 + 1));
    const size_t dev_len = static_cast<size_t>(dot - (c2 + 1));
    const size_t fn_len = static_cast<size_t>(end - (dot + 1));
    if (dom_len == 0 || dom_len > 8 || bus_len != 2 || dev_len != 2 || fn_len != 1) return {};

    std::string dom;
    dom.reserve(std::max<size_t>(4, dom_len));
    for (const char* p = start; p < c1; ++p) {
        if (hex_val(*p) < 0) return {};
        dom.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    while (dom.size() > 4 && dom.front() == '0') dom.erase(dom.begin());
    if (dom.size() < 4) dom.insert(dom.begin(), 4 - dom.size(), '0');

    const int b0 = hex_val(c1[1]);
    const int b1 = hex_val(c1[2]);
    const int d0 = hex_val(c2[1]);
    const int d1 = hex_val(c2[2]);
    const int fn = hex_val(dot[1]);
    if (b0 < 0 || b1 < 0 || d0 < 0 || d1 < 0 || fn < 0) return {};
    const int dev_val = (d0 << 4) | d1;
    if (dev_val > 0x1f || fn > 7) return {};

    std::string out;
    out.reserve(dom.size() + 8);
    out += dom;
    out.push_back(':');
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c1[1]))));
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c1[2]))));
    out.push_back(':');
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c2[1]))));
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c2[2]))));
    out.push_back('.');
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(dot[1]))));
    return out;
}

/// A sysfs number file's content ("/sys/.../numa_node": "1\n"): [0, 4096) with optional surrounding whitespace only;
/// -1 on anything else (" -1" - the unknown - included, it is the caller's own sentinel).
inline int parse_linux_numa_node(const char* text) {
    if (text == nullptr) return -1;
    const char* p = text;
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p == '\0') return -1;
    bool neg = false;
    if (*p == '-') {
        neg = true;
        ++p;
    } else if (*p == '+') {
        ++p;
    }
    if (!std::isdigit(static_cast<unsigned char>(*p))) return -1;
    long long v = 0;
    while (std::isdigit(static_cast<unsigned char>(*p))) {
        if (v < 4096) v = v * 10 + (*p - '0');
        ++p;
    }
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p != '\0') return -1;
    if (neg || v < 0 || v >= 4096) return -1;
    return static_cast<int>(v);
}

/// A Linux id list ("0-1", "0,2", "0-1\n"): ids in [0, max_id), ranges at most max_range long, at most max_total
/// ids.  `strict` refuses the whole list on anything malformed (a Mems_allowed_list entry must be exact); loose
/// (the cpulist shape) keeps what it can parse and skips the rest.  False when nothing parsed (`out` empty).
inline bool parse_linux_id_list(const char* text, int max_id, size_t max_range, size_t max_total, bool strict,
                                std::vector<int>& out) {
    out.clear();
    if (text == nullptr) return false;

    auto parse_nonneg = [max_id](const char* s, const char* e, int& value) -> bool {
        if (s >= e) return false;
        long long v = 0;
        for (const char* p = s; p < e; ++p) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
            v = v * 10 + (*p - '0');
            if (v >= max_id) return false;
        }
        value = static_cast<int>(v);
        return true;
    };

    const char* p = text;
    if (strict) {
        while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
        if (*p == '\0') return false;
    }

    while (true) {
        const char* tok_start = p;
        while (*p != '\0' && *p != ',') ++p;
        const char* tok_end = p;
        const bool has_comma = (*p == ',');
        if (has_comma) ++p;

        while (tok_start < tok_end && std::isspace(static_cast<unsigned char>(*tok_start))) ++tok_start;
        while (tok_end > tok_start && std::isspace(static_cast<unsigned char>(*(tok_end - 1)))) --tok_end;
        if (tok_start == tok_end) {
            if (strict) {
                out.clear();
                return false;
            }
            if (!has_comma) break;
            continue;
        }

        const char* dash = nullptr;
        for (const char* q = tok_start; q < tok_end; ++q) {
            if (*q == '-') {
                dash = q;
                break;
            }
        }

        if (dash == nullptr) {
            int id = 0;
            if (parse_nonneg(tok_start, tok_end, id) && out.size() < max_total) {
                out.push_back(id);
            } else if (strict) {
                out.clear();
                return false;
            }
        } else {
            int a = 0;
            int b = 0;
            if (parse_nonneg(tok_start, dash, a) && parse_nonneg(dash + 1, tok_end, b) && a <= b &&
                static_cast<size_t>(b - a) < max_range &&
                (!strict || out.size() + static_cast<size_t>(b - a + 1) <= max_total)) {
                for (int id = a; id <= b && out.size() < max_total; ++id) out.push_back(id);
            } else if (strict) {
                out.clear();
                return false;
            }
        }

        if (!has_comma) break;
    }
    return !out.empty();
}

/// /proc/self/status's Mems_allowed_list (the nodes a cpuset lets the process allocate memory on): parsed strictly,
/// false (and `out` empty) when the line is missing or malformed - an unreadable list must not read as "all nodes".
inline bool parse_proc_status_mems_allowed(const char* status_text, std::vector<int>& out) {
    out.clear();
    if (status_text == nullptr) return false;
    constexpr const char kKey[] = "Mems_allowed_list:";
    constexpr size_t kKeyLen = sizeof(kKey) - 1;
    const char* p = status_text;
    while (*p != '\0') {
        const char* line_start = p;
        while (*p != '\0' && *p != '\n') ++p;
        const char* line_end = p;
        if (*p == '\n') ++p;
        const size_t line_len = static_cast<size_t>(line_end - line_start);
        if (line_len >= kKeyLen && std::strncmp(line_start, kKey, kKeyLen) == 0) {
            const std::string val(line_start + kKeyLen, line_end);
            return parse_linux_id_list(val.c_str(), 4096, 4096, 4096, /*strict=*/true, out);
        }
    }
    return false;
}

enum class GpuNumaBindReason : int { kNone = 0, kGpuNode = 1 };

struct GpuNumaBindInput {
    bool enabled = false;        ///< SAGUARO_NUMA_CARD=1
    int threads = 1;             ///< the node must hold at least this many of the process's CPUs
    std::vector<int> gpu_nodes;  ///< per participating card, its node; -1 unknown
    std::vector<std::vector<int>> node_allowed_cpus;   ///< per node, the process's CPUs on it; < 2 entries: one node
    bool mems_known = false;     ///< Mems_allowed_list was readable
    std::vector<int> mems_allowed;
};

struct GpuNumaBindDecision {
    int node = -1;
    GpuNumaBindReason reason = GpuNumaBindReason::kNone;
};

/// The bind decision, PR 607's decide_linux_numa_node without its page-cache branch (this tree has no stay_near's
/// expert spans to sample).  kGpuNode only when every participating card sits on ONE node that the process may
/// allocate on and that holds at least `threads` of its CPUs; every other shape is kNone (the bind is not made).
inline GpuNumaBindDecision decide_gpu_numa_bind(const GpuNumaBindInput& in) {
    GpuNumaBindDecision out;
    if (!in.enabled) return out;

    size_t active_nodes = 0;
    for (const auto& cpus : in.node_allowed_cpus)
        if (!cpus.empty()) ++active_nodes;
    if (in.node_allowed_cpus.size() < 2 || active_nodes < 2) return out;   // one node, or an external taskset/cpuset

    int g = -1;
    bool common = !in.gpu_nodes.empty();
    for (int x : in.gpu_nodes) {
        if (x < 0 || (g >= 0 && x != g)) { common = false; break; }
        g = x;
    }
    if (!common || g < 0 || static_cast<size_t>(g) >= in.node_allowed_cpus.size()) return out;
    if (static_cast<int>(in.node_allowed_cpus[static_cast<size_t>(g)].size()) < std::max(1, in.threads)) return out;
    if (in.mems_known &&
        std::find(in.mems_allowed.begin(), in.mems_allowed.end(), g) == in.mems_allowed.end())
        return out;

    out.node = g;
    out.reason = GpuNumaBindReason::kGpuNode;
    return out;
}

}  // namespace strata::platform