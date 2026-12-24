// runtime/exec/include/saguaro/exec/facts.hpp - the facts exec::choose computes from (PLAN-migration P9 item
// 1; PLAT-3).  Pure data: the load-time probe (the driver's per-card figures, the P2P/NVLink matrix it measures
// or reports, the NUMA placement) is not this library's - choose() is handed facts, the way mem::Planner is
// (runtime/mem/include/saguaro/mem/planner.hpp).  The tests hand it fake facts (the five topologies of
// PLAN-p9-exec-choose: mangonel's 4xT4 two-socket box, mortar's one card, Paul's P40 + GTX 1080 without P2P,
// a fake 4xV100 NVLink box, a fake 8-card box).
//
// The shapes follow ARCH 6's Topology/DeviceInfo/LinkMatrix ("bw, p2p, nvlink, numa of each"), narrowed to
// what the chooser needs: the card set, the link matrix, the model's shape and the config's limits.  No
// capability inheritance, no refusal here (PLAT-5 lives in the caller): choose() always answers with a plan,
// the conservative layer-split default included (rules.hpp's fallback row).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace saguaro::exec {

/// One card, as the probe reports it.  `numa_node` is the socket the card sits on (CTX-3a's placement; -1 =
/// not placed - the tree carries no NUMA figure for every host but mangonel's).
struct DeviceFact {
    int id = -1;                 // the engine's device index (the CUDA/HIP id)
    std::string name;            // "Tesla T4" and the like - the same name + VRAM + compute capability = the same card
    uint64_t vram_bytes = 0;
    int numa_node = -1;
    int cc_major = 0;            // the compute capability (sm_75 -> 7, 5): the PLAT-6 toolchain split and the
    int cc_minor = 0;            // capability classes read it; the chooser only compares cards with it
};

/// The link matrix, as measured (probed at load, or the driver's own figures).  Both matrices are indexed
/// by DEVICE ID (DeviceFact::id): row a, column b is the link a -> b; an absent pair reads 0.
/// - `p2p_gbs[a][b]`: the device a -> b peer bandwidth in GB/s (cudaDeviceCanAccessPeer + the timed copy, or
///   0 where there is no P2P - the host bounce then carries the traffic, ARCH 6's HostBounceComm);
/// - `nvlink_gbs[a][b]`: the NVLink bandwidth in GB/s, 0 where the pair has none (the V100-box case);
/// - `host_gbs`: the measured pinned-host bounce bandwidth (D2H + H2D over the ring); 0 = not measured, and
///   the table's default stands in (choose.hpp's kHostBounceDefaultGbs, the tree's measured PCIe 3.0 x16
///   figure - saguaro_qfn/core/pcie_fast_link.hpp:11).
struct LinkFacts {
    std::vector<std::vector<double>> p2p_gbs;
    std::vector<std::vector<double>> nvlink_gbs;
    double host_gbs = 0;
};

/// The machine's cards and links.  Empty devices = no card (the caller's problem, not this library's).
struct TopologyFacts {
    std::vector<DeviceFact> devices;
    LinkFacts links;
};

/// The model's shape, as far as the plan needs it: the layer count the split cuts, the expert count that
/// decides EP from TP, the weight bytes the stages must hold, and the hidden x activation-dtype figure that
/// sizes every step's traffic.  The test model is Qwen4-35B-A3B UD-Q4_K_XL's shape (tests/fixtures/mem_planner/
/// mangonel.txt's geometry: 40 routed layers, 8 experts, hidden 2048), overridable.
struct ModelShape {
    int n_layers = 0;
    int n_experts = 0;           // 0 = dense (no EP, no ExpertHome entries)
    uint64_t weights_bytes = 0;  // the whole file's weights
    uint64_t expert_bytes = 0;   // the routed experts' share (a subset of weights_bytes on an MoE)
    uint64_t hidden = 0;         // the hidden size: activation bytes per token = hidden * act_bytes
    uint64_t act_bytes = 2;      // the activation dtype's bytes (BF16 = 2)
    bool moe() const { return n_experts > 0; }
};

/// What the config allows (ARCH 6's config::Resolved, exec's slice of it; P9 item 3 wires the real resolver).
struct ChooseConfig {
    int batch = 1;               // the conversations the plan serves at once (the step's token count)
    int tp_cap = 0;              // 0 = no cap; else the widest tensor parallel the operator allows
    bool allow_tp = true;
    bool allow_ep = true;
};

/// The topology reduced to the shapes the measured rules match on (rules.hpp's rows).  Derived from
/// TopologyFacts by summarize(); every figure here is a count or a comparison, never a bandwidth.
struct TopoSummary {
    int n = 0;                   // the card count
    int n_sockets = 1;           // the distinct placed NUMA nodes; 1 when no card is placed (or one socket)
    int socket_group = 0;        // the cards every socket holds, when every socket holds the same count >= 2;
                                 // else 0 (uneven, or a single unplaced socket of n < 2)
    bool homogeneous = false;    // every card: the same name, VRAM and compute capability
    bool any_p2p = false;        // some pair has P2P
    bool nvlink_all = false;     // every pair has NVLink (n >= 2)
    bool p2p_local = false;      // no P2P between cards on different sockets (unplaced cards count as their
                                 // own socket, so a half-placed box is never "local")
    bool small_card = false;     // the smallest card holds under half of the largest card's VRAM
                                 // (kPeerTierVramRatio: Paul's 8 GB GTX 1080 beside a 24 GB P40)
    uint64_t min_vram = 0;
    uint64_t max_vram = 0;
};

/// The Paul rule's VRAM ratio, as data: the smallest card under kPeerTierVramRatio x the largest is a peer
/// expert tier, not a layer stage (the measured 8/24 = 0.33; a 12 + 12 GB box is 1.0 and layer-splits).
inline constexpr double kPeerTierVramRatio = 0.5;

TopoSummary summarize(const TopologyFacts& topo);

}  // namespace saguaro::exec