// include/saguaro_qfn/platform/numa_cpus.hpp - the CPUs of a NUMA node, and a thread pinned to them (SAGUARO_PARALLEL_LOAD:
// the thread that fills a layer's expert RAM runs on the node of the card that runs the layer).  Linux only; elsewhere
// a node has no CPUs listed and pinning does nothing.
#pragma once

#include <string>
#include <vector>

namespace strata::platform {

/// "0-9,20-29" -> {0..9, 20..29}; malformed parts are skipped.
std::vector<int> parse_cpulist(const std::string& s);
/// The online CPUs of `node` (/sys/devices/system/node/nodeN/cpulist); empty when unknown.
std::vector<int> numa_node_cpus(int node);
/// Pins the calling thread to `cpus`; false when empty or refused.
bool pin_this_thread(const std::vector<int>& cpus);
/// Per NUMA node, the CPUs the process may run on there (the node's cpulist intersected with the process's own
/// affinity mask - an external taskset/cpuset shows up as the other nodes' lists coming up short).  Indexed by node
/// id; EMPTY on a single-node host (fewer than two node<N> folders) and off Linux - SAGUARO_NUMA_CARD's no-op shape.
std::vector<std::vector<int>> numa_allowed_cpus_by_node();

}  // namespace strata::platform
