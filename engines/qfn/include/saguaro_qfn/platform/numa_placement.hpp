// include/saguaro_qfn/platform/numa_placement.hpp - the map's M2 (platform/): R86's placement half (the
// SAGUARO_NUMA_PLACE / SAGUARO_NUMA_CARD / SAGUARO_PARK_NUMA block) moved verbatim out of generate.cpp's main()
// (P4 split's step 2, PLAN-p4-qfn-host-api); src/platform/numa_placement.cpp holds the definition.
//
// Not CPU-only: the card's NUMA node comes from the driver (saguaro_qfn/core/numa_place.hpp reaches <cuda_runtime.h>),
// so the seat is strata_core's beside the PCIe probes, and the Metal build compiles the .cpp under metal_compat like
// the host sources above it (metal/CMakeLists.txt's host list).  The block's two state - numa_why, numa_layer_nodes -
// stays in main() (the arena wiring and the start-up line read it later) and the state carries it by reference; the
// block's `stages` is main()'s vector of unique_ptr<GpuStage>, a main()-local type the state cannot name, so it
// reaches them the way SplitSearchState does (saguaro_qfn/exec/split_search.hpp): stage_dev(i) = stages[i]->dev over
// stage_count.  Everything else - the getenv read, the decision calls, the three saying lines - moved verbatim.
#pragma once

#include <cstdint>    // int64_t (n_layers, split_at's element)
#include <functional> // std::function (stage_dev - SplitSearchState's seam, split_search.hpp)
#include <string>     // std::string (numa_why)
#include <vector>     // std::vector (split_at, numa_layer_nodes)

#include "saguaro_qfn/config/options.hpp"   // strata::config::Options (the block's o.expert_cache_remote / o.peer_device)

namespace strata::platform {

/// The placement half's state: main()'s locals by reference (every read sees the same variable the block read), the
/// two state it fills by reference, and the stages' devices through SplitSearchState's seam.
struct NumaPlacementState {
    const bool& multi_gpu;                    ///< multi_gpu: a layer split is in play
    const bool& split_same;                   ///< split_same: every stage on one card (the placement's gate)
    const int& primary_device;                ///< primary_device: CUDA0
    const int64_t& n_layers;                  ///< g.n_layers: the model's layer count
    const std::vector<int64_t>& split_at;     ///< split_at: the split search's boundaries
    std::function<int(size_t)> stage_dev;     ///< stages[i]->dev: the GpuStage field the block reads (split_search.hpp's seam)
    int stage_count;                          ///< (int) stages.size(): the layer split's stages after CUDA0
    const strata::config::Options& o;         ///< o: the expert cache's remote peers + the P2P peer device
    const int* remote_dev;                    ///< remote_dev: the expert cache's peer devices (-1: none)
    std::string& numa_why;                    ///< numa_why: the placement's saying (the block fills it; the start-up line reads it)
    std::vector<int>& numa_layer_nodes;       ///< numa_layer_nodes: each layer's node (the block fills it; the arena wiring reads it)
};

void numa_placement(const NumaPlacementState& st);

}  // namespace strata::platform
