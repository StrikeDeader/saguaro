// runtime/exec/include/saguaro/exec/plan.hpp - what exec::choose answers with (PLAN-migration P9 item 1;
// ARCH 6's Plan/StagePlan/ExpertHome/Comm).  One plan object for every engine: the layer split / tensor
// parallel / expert parallel per card set, the link each step's traffic takes (NVLink, P2P on one socket,
// the host bounce across sockets, or none), and the expected cost per step from the probed facts.  No engine
// reads this yet - P9 item 3 switches them one at a time, each only where its G3 is at least today's speed
// (ARCH 6); until then this is the library and its tests (runtime/exec/tests/choose_test.cpp).
//
// The Comm implementations (NcclComm/RcclComm, PeerComm, HostBounceComm - ARCH 6) are P9 item 2; the plan
// names the link kind per step so they can be picked up per step without re-choosing.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace saguaro::exec {

/// The link a step's traffic takes (ARCH 6: "one interface; implementations chosen per link").
enum class CommKind {
    None,        // one card, or a step that moves nothing (Metal: single device, no Comm)
    Nvlink,      // NCCL/RCCL over NVLink (the V100-box case: a different LinkMatrix, the same design)
    Peer,        // cudaMemcpyPeerAsync / hipMemcpyPeer within one socket pair (PeerComm)
    HostBounce,  // the pinned host ring: across sockets, or without P2P (HostBounceComm)
};

const char* comm_name(CommKind k);

/// One stage of the plan: the card set that runs a layer range, how the cards inside it parallelise, and
/// the links its traffic and its hand-off take.
struct StagePlan {
    std::vector<int> devs;       // the stage's cards, in stage order (the engine's device indices)
    int layer_begin = 0;         // the layers this stage runs: [layer_begin, layer_end)
    int layer_end = 0;
    int tp = 1;                  // the tensor-parallel width inside the stage (1 = no TP)
    int ep = 1;                  // the expert-parallel width inside the stage (1 = no EP)
    CommKind within = CommKind::None;   // the link the stage's TP/EP collectives take
    CommKind handoff = CommKind::None;  // the link this stage hands its activations to the next stage
    double cost_ms = 0;          // the expected per-step cost of this stage's own traffic (the model in choose.hpp)
};

/// Where one (layer, expert) is served from (ARCH 6's ExpertHome: dev | peer(dev) | host | file).  The plan
/// gives every expert of an MoE a home; the residency policy (SCHED-7, D-022) decides what stays cached,
/// this decides where it is served from when it is.
struct ExpertHome {
    int layer = 0;
    int expert = 0;
    int dev = -1;                // the card that serves it
    CommKind move = CommKind::None;   // the link its rows travel (None = it is computed where it lives)
};

/// The plan: one object for every engine (PLAT-3's "N-way and topology-aware", by construction).
struct Plan {
    std::vector<StagePlan> stages;
    std::vector<ExpertHome> experts;
    double total_cost_ms = 0;    // the sum of the stages' costs (the expected per-step communication cost)
    const char* rule = "";       // the measured rule that fired (rules.hpp's row id; "layer-split-default"
                                 // when no row matched and the conservative default answered)
    std::vector<std::string> notes;   // why, in the load line's words
};

}  // namespace saguaro::exec