// src/platform/numa_cpus.cpp - see numa_cpus.hpp.
#include "saguaro_qfn/platform/numa_cpus.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(__linux__)
#include <dirent.h>
#include <pthread.h>
#include <sched.h>
#endif

namespace strata::platform {

std::vector<int> parse_cpulist(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string part;
    while (std::getline(ss, part, ',')) {
        if (part.empty() || part.find_first_not_of("0123456789-\n ") != std::string::npos) continue;
        const size_t dash = part.find('-');
        char* end = nullptr;
        const long a = std::strtol(part.c_str(), &end, 10);
        if (end == part.c_str() || a < 0) continue;
        long b = a;
        if (dash != std::string::npos) {
            const char* q = part.c_str() + dash + 1;
            b = std::strtol(q, &end, 10);
            if (end == q || b < a) continue;
        }
        for (long c = a; c <= b && c < 65536; ++c) out.push_back((int) c);
    }
    return out;
}

std::vector<int> numa_node_cpus(int node) {
#if defined(__linux__)
    if (node < 0) return {};
    std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string line;
    if (!std::getline(f, line)) return {};
    return parse_cpulist(line);
#else
    (void) node;
    return {};
#endif
}

bool pin_this_thread(const std::vector<int>& cpus) {
#if defined(__linux__)
    if (cpus.empty()) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : cpus)
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof set, &set) == 0;
#else
    (void) cpus;
    return false;
#endif
}

std::vector<std::vector<int>> numa_allowed_cpus_by_node() {
#if defined(__linux__)
    // (SAGUARO_NUMA_CARD, port of PolyStrata PR 607's read_linux_numa_allowed_cpus)
    DIR* dir = opendir("/sys/devices/system/node");
    if (dir == nullptr) return {};
    std::vector<int> node_ids;
    while (const dirent* ent = readdir(dir)) {
        if (std::strncmp(ent->d_name, "node", 4) != 0) continue;
        const char* s = ent->d_name + 4;
        if (*s == '\0') continue;
        int id = 0;
        bool ok = true;
        for (const char* p = s; *p != '\0'; ++p) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) {
                ok = false;
                break;
            }
            id = id * 10 + (*p - '0');
            if (id >= 4096) {
                ok = false;
                break;
            }
        }
        if (ok) node_ids.push_back(id);
    }
    closedir(dir);
    if (node_ids.size() < 2) return {};   // a single-node host: nothing to bind

    cpu_set_t may;
    if (sched_getaffinity(0, sizeof may, &may) != 0) return {};

    const int max_id = *std::max_element(node_ids.begin(), node_ids.end());
    std::vector<std::vector<int>> out((size_t) max_id + 1);
    for (int id : node_ids) {
        std::vector<int>& allowed = out[(size_t) id];
        for (int cpu : numa_node_cpus(id))
            if (cpu >= 0 && cpu < CPU_SETSIZE && CPU_ISSET(cpu, &may)) allowed.push_back(cpu);
    }
    return out;
#else
    return {};
#endif
}

}  // namespace strata::platform
