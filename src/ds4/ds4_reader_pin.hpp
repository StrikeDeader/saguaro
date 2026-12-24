#pragma once

#include "ds4_os.hpp"

#include <vector>

namespace maya::ds4 {

// The CPUs a GPU's prompt-path readers pin to: its NUMA node's physical cores, each by its first logical CPU.
// Empty - nothing pinned, as before - when the node is unknown (-1: a VM, no NUMA, not Linux, no sysfs answer),
// the host has a single node, or the topology is empty.  (The decode lanes have their own per-node pools; this
// is the prompt path's.)
inline std::vector<int> reader_node_cpus(const std::vector<std::vector<os::Core>>& core_threads, int node) {
    std::vector<int> cpus;
    if (core_threads.size() > 1 && node >= 0 && (size_t) node < core_threads.size())
        for (const os::Core& c : core_threads[(size_t) node]) cpus.push_back(c.cpus[0]);
    return cpus;
}

}  // namespace maya::ds4