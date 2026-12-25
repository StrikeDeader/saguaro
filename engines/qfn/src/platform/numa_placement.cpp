// src/platform/numa_placement.cpp - the map's M2 (platform/): R86's placement half (the SAGUARO_NUMA_PLACE /
// NUMA_CARD / PARK_NUMA block) moved verbatim out of generate.cpp's main() (include/saguaro_qfn/platform/numa_placement.hpp
// declares the state + the entry).  The bodies are the moved ones; the disclosed differences are the state bindings
// below, the two `stages` loops becoming stage_dev/stage_count index loops (SplitSearchState's seam - GpuStage is a
// main()-local type the state cannot name), and g.n_layers becoming the bound n_layers.  Everything else - the getenv
// read, the decision calls, the three saying lines - is the moved text line for line (scratch/p4m2/verbatim_check.py).
#include "saguaro_qfn/platform/numa_placement.hpp"

#include "saguaro_qfn/core/numa_place.hpp"    // strata::core::numa_place_configure / numa_place_node / device_numa_node
#include "saguaro_qfn/core/park_numa.hpp"     // strata::core::park_numa_enable (the X3 block)
#include "saguaro_qfn/platform/gpu_numa.hpp"  // strata::platform::is_gpu_numa_card_on / parse_proc_status_mems_allowed / decide_gpu_numa_bind
#include "saguaro_qfn/platform/numa.hpp"      // strata::platform::numa_layer_nodes
#include "saguaro_qfn/platform/numa_cpus.hpp" // strata::platform::numa_allowed_cpus_by_node / pin_this_thread

#include <cstdint>  // int64_t (the bindings' n_layers / split_at)
#include <cstdio>   // std::fprintf / std::fopen / std::fgets / std::fclose (the sayings + the Mems_allowed_list read)
#include <cstdlib>  // std::getenv (SAGUARO_NUMA_CARD)
#include <string>   // std::string (numa_why, the status read)
#include <vector>   // std::vector (devs, bind_devs, nodes)

namespace strata::platform {

void numa_placement(const NumaPlacementState& st) {
    const bool& multi_gpu = st.multi_gpu;
    const bool& split_same = st.split_same;
    const int& primary_device = st.primary_device;
    const int64_t& n_layers = st.n_layers;
    const std::vector<int64_t>& split_at = st.split_at;
    const strata::config::Options& o = st.o;
    const int* const remote_dev = st.remote_dev;
    std::string& numa_why = st.numa_why;
    std::vector<int>& numa_layer_nodes = st.numa_layer_nodes;

    // SAGUARO_NUMA_PLACE=1: a split whose cards sit on different NUMA nodes keeps each stage's host memory (expert RAM of
    // its layers, staging, hand-offs, KV copies) on its card's node; allocations under a stage's OnDevice follow it
    if (multi_gpu && !split_same) {
        std::vector<int> devs = {primary_device};
        for (int i = 0; i < st.stage_count; ++i) devs.push_back(st.stage_dev((size_t) i));
        if (strata::core::numa_place_configure(devs, numa_why)) {
            std::vector<int> nodes;
            for (const int d : devs) nodes.push_back(strata::core::numa_place_node(d));
            numa_layer_nodes = strata::platform::numa_layer_nodes(n_layers, split_at, nodes);
        }
    }
    // SAGUARO_NUMA_CARD=1 (opt-in; port of PolyStrata PR 607's GPU-node bind): THIS thread - the one that drives and
    // launches the cards - bound to the NUMA node the cards hang off, before the expert arena, the CPU pool and every
    // later thread exists: they inherit this mask, so the arena's loaders first-touch their pages on the card's node
    // and the driver's callback thread warms up beside it (0.1.43.1's warm-up below runs under it, before the pool).  The decision is gpu_numa.hpp's - every participating card on ONE node (a layer split, the helper caches,
    // the P2P peer included: cards across nodes stay unbound), the node allowed by Mems_allowed_list, holding at
    // least one of the process's CPUs - and every refusal is a no-op.  The pool's workers still pin themselves to
    // their own cores (SAGUARO_NUMA_POOL/SPLIT place them; the split's own decision is the pool's), so `threads` is
    // the one thread being bound.  Thread placement only: the same bytes, the same tokens.  Off unless the switch
    // says 1; a single-node box, Windows and the Metal build never get here.
#if defined(__linux__)
    if (strata::platform::is_gpu_numa_card_on(std::getenv("SAGUARO_NUMA_CARD"))) {
        std::vector<int> bind_devs = {primary_device};
        if (multi_gpu && !split_same)
            for (int i = 0; i < st.stage_count; ++i) bind_devs.push_back(st.stage_dev((size_t) i));
        for (int r = 0; r < 3; ++r)
            if (o.expert_cache_remote[(size_t) r] > 0 && remote_dev[r] >= 0) bind_devs.push_back(remote_dev[r]);
        if (o.peer_device >= 1) bind_devs.push_back(o.peer_device);
        strata::platform::GpuNumaBindInput in{};
        in.enabled = true;
        in.threads = 1;
        in.gpu_nodes.reserve(bind_devs.size());
        for (const int d : bind_devs) in.gpu_nodes.push_back(strata::core::device_numa_node(d));
        in.node_allowed_cpus = strata::platform::numa_allowed_cpus_by_node();
        {
            std::string status;
            if (FILE* f = std::fopen("/proc/self/status", "r")) {
                char buf[4096];
                while (std::fgets(buf, sizeof buf, f)) status.append(buf);
                std::fclose(f);
            }
            in.mems_known = strata::platform::parse_proc_status_mems_allowed(status.c_str(), in.mems_allowed);
        }
        const strata::platform::GpuNumaBindDecision dec = strata::platform::decide_gpu_numa_bind(in);
        std::string card_nodes;
        for (size_t i = 0; i < bind_devs.size(); ++i) {
            if (i > 0) card_nodes += ", ";
            card_nodes += "CUDA" + std::to_string(bind_devs[i]) + " node " + std::to_string(in.gpu_nodes[i]);
        }
        if (dec.node >= 0 && strata::platform::pin_this_thread(in.node_allowed_cpus[(size_t) dec.node])) {
            std::fprintf(stderr, "saguaro generate: SAGUARO_NUMA_CARD: the engine's thread is bound to NUMA node %d "
                                 "(%s); the threads it starts inherit the node, the CPU pool's workers keep their own "
                                 "pins\n", dec.node, card_nodes.c_str());
        } else if (dec.node >= 0) {
            std::fprintf(stderr, "saguaro generate: SAGUARO_NUMA_CARD: the bind to NUMA node %d was refused "
                                 "(%s); the threads run as before\n", dec.node, card_nodes.c_str());
        } else {
            size_t active_nodes = 0;
            for (const auto& cpus : in.node_allowed_cpus)
                if (!cpus.empty()) ++active_nodes;
            std::fprintf(stderr, "saguaro generate: SAGUARO_NUMA_CARD: no bind (%s; %zu NUMA node(s), %zu with the "
                                 "process's CPUs; Mems_allowed_list %s)\n", card_nodes.c_str(),
                         in.node_allowed_cpus.size(), active_nodes, in.mems_known ? "read" : "unreadable");
        }
    }
#else
    if (strata::platform::is_gpu_numa_card_on(std::getenv("SAGUARO_NUMA_CARD")))
        std::fprintf(stderr, "saguaro generate: SAGUARO_NUMA_CARD: off - the GPU-node bind is Linux only\n");
#endif
    // X3 (SAGUARO_PARK_NUMA=1, any card count): the parked conversations' 16 MiB segments land on the parking
    // thread's NUMA node (placement set before their first touch, and the block pool aims takes at the taker's
    // node) - the parked bytes' other half, next to SAGUARO_NUMA_PLACE's pinned pools
    {
        std::string pn_why;
        if (strata::core::park_numa_enable(pn_why))
            std::fprintf(stderr, "saguaro serve: parked K/V NUMA (SAGUARO_PARK_NUMA): %s\n", pn_why.c_str());
    }
}

}  // namespace strata::platform
