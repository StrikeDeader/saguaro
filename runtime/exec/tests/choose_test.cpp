// @rule PLAT-3
// runtime/exec/tests/choose_test.cpp - the pure exec::choose's tests (PLAN-migration P9 item 1; PLAT-3:
// multi-GPU designs are N-way and topology-aware).  The plan's five topologies as FAKE facts - mangonel's
// 4xT4 two-socket box (P2P only within a pair), mortar's one card, Paul's P40 + GTX 1080 without P2P (the
// peer-device case), a fake 4xV100 NVLink box, a fake 8-card box - plus the rule table's own rows (the
// no-P2P default, the mixed default, the conservative fallback), the config's levers (EP off, TP cap, batch)
// and the cost model's arithmetic.  No GPU: the chooser is pure arithmetic over probed facts, and every
// figure here is a byte count over a GB/s figure.  The model is Qwen4-35B-A3B UD-Q4_K_XL's shape (the
// production fixtures' geometry: 40 routed layers, 8 experts, hidden 2048), overridable.
#include "saguaro/exec/choose.hpp"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace ex = saguaro::exec;

static int fails = 0;
static long checks = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        ++checks;                                                                            \
        if (!(x)) std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #x), ++fails;  \
    } while (0)

namespace {

using namespace ex;

const uint64_t GiB = 1024ull * 1024ull * 1024ull;

/// Qwen4-35B-A3B UD-Q4_K_XL's shape (tests/fixtures/mem_planner/mangonel.txt's geometry: 40 routed layers,
/// 8 experts, hidden 2048; the GGUF's 24719106144 B and the routed share's 23311270389 B), overridable.
ModelShape qwen4() {
    ModelShape m;
    m.n_layers = 40;
    m.n_experts = 8;
    m.weights_bytes = 24719106144ull;
    m.expert_bytes = 23311270389ull;
    m.hidden = 2048;
    m.act_bytes = 2;
    return m;
}

ModelShape dense() {
    ModelShape m = qwen4();
    m.n_experts = 0;
    m.expert_bytes = 0;
    return m;
}

DeviceFact card(int id, const char* name, uint64_t vram, int node, int cmaj, int cmin) {
    DeviceFact d;
    d.id = id;
    d.name = name;
    d.vram_bytes = vram;
    d.numa_node = node;
    d.cc_major = cmaj;
    d.cc_minor = cmin;
    return d;
}

ChooseConfig cfg(int batch = 1) {
    ChooseConfig c;
    c.batch = batch;
    return c;
}

/// mangonel's box (tests/fixtures/mem_planner/mangonel.txt): 4x Tesla T4 15 GiB (sm_75), two sockets 2+2,
/// P2P only within a pair (the plan's measured rule), the host bounce measured at 5 GB/s for the pins.
TopologyFacts mangonel() {
    TopologyFacts t;
    t.devices = {card(0, "Tesla T4", 15ull * GiB, 0, 7, 5), card(1, "Tesla T4", 15ull * GiB, 0, 7, 5),
                 card(2, "Tesla T4", 15ull * GiB, 1, 7, 5), card(3, "Tesla T4", 15ull * GiB, 1, 7, 5)};
    t.links.p2p_gbs = {{0, 10.0, 0, 0}, {10.0, 0, 0, 0}, {0, 0, 0, 10.0}, {0, 0, 10.0, 0}};
    t.links.host_gbs = 5.0;
    return t;
}

/// mortar's box: one card (the 9070 XT; HIP, so no compute capability to report).
TopologyFacts mortar() {
    TopologyFacts t;
    t.devices = {card(0, "AMD Radeon RX 9070 XT", 16ull * GiB, -1, 0, 0)};
    return t;
}

/// Paul's box (docs/RELEASE-CHECKS.md's row + the plan's peer-device case): a Tesla P40 24 GiB (sm_61) and
/// a GeForce GTX 1080 8 GiB, no P2P between them, no NUMA figure (the tree carries none for Paul).
TopologyFacts paul() {
    TopologyFacts t;
    t.devices = {card(0, "Tesla P40", 24ull * GiB, -1, 6, 1), card(1, "GeForce GTX 1080", 8ull * GiB, -1, 6, 1)};
    return t;
}

/// The fake NVLink box: 4x Tesla V100 16 GiB (sm_70), every pair NVLink at 25 GB/s.
TopologyFacts v100_nvlink() {
    TopologyFacts t;
    t.devices = {card(0, "Tesla V100", 16ull * GiB, 0, 7, 0), card(1, "Tesla V100", 16ull * GiB, 0, 7, 0),
                 card(2, "Tesla V100", 16ull * GiB, 1, 7, 0), card(3, "Tesla V100", 16ull * GiB, 1, 7, 0)};
    t.links.nvlink_gbs = {{0, 25.0, 25.0, 25.0}, {25.0, 0, 25.0, 25.0},
                          {25.0, 25.0, 0, 25.0}, {25.0, 25.0, 25.0, 0}};
    t.links.host_gbs = 5.0;
    return t;
}

/// The fake 8-card box: 8x Tesla T4, four sockets 2+2+2+2, P2P only within each pair (the N-way shape:
/// the same row mangonel matches, four stages instead of two).
TopologyFacts eight_card() {
    TopologyFacts t;
    for (int i = 0; i < 8; ++i) t.devices.push_back(card(i, "Tesla T4", 15ull * GiB, i / 2, 7, 5));
    t.links.p2p_gbs.assign(8, std::vector<double>(8, 0.0));
    for (int p = 0; p < 8; p += 2) {
        t.links.p2p_gbs[p][p + 1] = 10.0;
        t.links.p2p_gbs[p + 1][p] = 10.0;
    }
    t.links.host_gbs = 5.0;
    return t;
}

bool close_to(double a, double b) { return std::fabs(a - b) < 1e-12; }

}  // namespace

int main() {
    // ---- the rule table's own shape: first match wins, the fallback never refuses (PLAT-5) ----
    {
        const TopologyFacts t = mangonel();
        const TopoSummary s = summarize(t);
        CHECK(s.n == 4);
        CHECK(s.n_sockets == 2);
        CHECK(s.socket_group == 2);
        CHECK(s.homogeneous);
        CHECK(s.any_p2p);
        CHECK(!s.nvlink_all);
        CHECK(s.p2p_local);
        CHECK(!s.small_card);
        const Rule* r = first_matching_rule(s);
        CHECK(r != nullptr && std::string(r->id) == "socket-pairs");
        // the table is data: six rows, in the order the plan lists the measured cases
        CHECK(measured_rules().size() == 6);
        CHECK(std::string(measured_rules()[0].id) == "one-card");
        CHECK(std::string(measured_rules()[1].id) == "nvlink-flat");
        CHECK(std::string(measured_rules()[2].id) == "socket-pairs");
        CHECK(std::string(measured_rules()[3].id) == "peer-tier");
        CHECK(std::string(measured_rules()[4].id) == "no-p2p-split");
        CHECK(std::string(measured_rules()[5].id) == "mixed-split");
    }

    // ---- mortar: one card, one stage, no Comm, no cost ----
    {
        const Plan p = choose(qwen4(), mortar(), cfg());
        CHECK(std::string(p.rule) == "one-card");
        CHECK(p.stages.size() == 1);
        CHECK(p.stages[0].devs == std::vector<int>({0}));
        CHECK(p.stages[0].layer_begin == 0 && p.stages[0].layer_end == 40);
        CHECK(p.stages[0].tp == 1 && p.stages[0].ep == 1);
        CHECK(p.stages[0].within == CommKind::None && p.stages[0].handoff == CommKind::None);
        CHECK(close_to(p.stages[0].cost_ms, 0.0) && close_to(p.total_cost_ms, 0.0));
        CHECK(p.experts.size() == 40 * 8);
        for (const ExpertHome& h : p.experts) {
            CHECK(h.dev == 0 && h.move == CommKind::None);
        }
        CHECK(!p.notes.empty());
    }

    // ---- mangonel: 2+2 across sockets - two stages, EP within the pair over P2P, host bounce across ----
    {
        const Plan p = choose(qwen4(), mangonel(), cfg());
        CHECK(std::string(p.rule) == "socket-pairs");
        CHECK(p.stages.size() == 2);
        CHECK(p.stages[0].devs == std::vector<int>({0, 1}));
        CHECK(p.stages[1].devs == std::vector<int>({2, 3}));
        CHECK(p.stages[0].layer_begin == 0 && p.stages[0].layer_end == 20);
        CHECK(p.stages[1].layer_begin == 20 && p.stages[1].layer_end == 40);
        for (const StagePlan& st : p.stages) {
            CHECK(st.tp == 1 && st.ep == 2);
            CHECK(st.within == CommKind::Peer);
        }
        CHECK(p.stages[0].handoff == CommKind::HostBounce);   // across the sockets, no P2P between 1 and 2
        CHECK(p.stages[1].handoff == CommKind::None);
        // the cost model: EP width 2 moves 2*(2-1)/2 = 1.0 of the step's 4096 activation bytes per layer,
        // over the pair's 10 GB/s; the hand-off moves the step's bytes once over the 5 GB/s ring.
        const double within = 4096.0 * 20 / (10.0 * 1e9) * 1000.0;          // 0.008192 ms
        const double hand = 4096.0 * 1 / (5.0 * 1e9) * 1000.0;               // 0.0008192 ms
        CHECK(close_to(p.stages[0].cost_ms, within + hand));
        CHECK(close_to(p.stages[1].cost_ms, within));
        CHECK(close_to(p.total_cost_ms, 2 * within + hand));
        // the expert homes: EP spreads each layer's 8 experts over the pair, over the same P2P link
        CHECK(p.experts.size() == 40 * 8);
        for (const ExpertHome& h : p.experts) {
            const std::vector<int> stage_devs = h.layer < 20 ? std::vector<int>({0, 1}) : std::vector<int>({2, 3});
            CHECK(h.dev == stage_devs[h.expert % 2] && h.move == CommKind::Peer);
        }
        // the batch lever: four conversations' worth of activations, linearly
        const Plan p4 = choose(qwen4(), mangonel(), cfg(4));
        const double within4 = 4096.0 * 4 * 20 / (10.0 * 1e9) * 1000.0;
        const double hand4 = 4096.0 * 4 / (5.0 * 1e9) * 1000.0;
        CHECK(close_to(p4.stages[0].cost_ms, within4 + hand4));
        CHECK(close_to(p4.total_cost_ms, 2 * within4 + hand4));
        // EP off: the pair tensor-parallelises instead, and the experts shard (no single home)
        ChooseConfig no_ep = cfg();
        no_ep.allow_ep = false;
        const Plan pt = choose(qwen4(), mangonel(), no_ep);
        CHECK(pt.stages[0].tp == 2 && pt.stages[0].ep == 1);
        CHECK(close_to(pt.stages[0].cost_ms, within + hand));
        for (const ExpertHome& h : pt.experts) CHECK(h.dev == -1 && h.move == CommKind::None);
        // a dense model on the same box: TP within the pair, no expert homes at all
        const Plan pd = choose(dense(), mangonel(), cfg());
        CHECK(pd.stages[0].tp == 2 && pd.stages[0].ep == 1);
        CHECK(pd.experts.empty());
        // the TP cap binds the width
        ChooseConfig capped = cfg();
        capped.tp_cap = 1;
        const Plan pc = choose(dense(), mangonel(), capped);
        CHECK(pc.stages[0].tp == 1 && pc.stages[0].ep == 1);
        CHECK(close_to(pc.stages[0].cost_ms, hand));   // width 1: no collective, the hand-off only
    }

    // ---- Paul: P40 + 1080 without P2P - the peer-device case ----
    {
        const TopologyFacts t = paul();
        const TopoSummary s = summarize(t);
        CHECK(!s.homogeneous);
        CHECK(!s.any_p2p);
        CHECK(s.small_card);            // 8 GiB < 0.5 x 24 GiB (kPeerTierVramRatio)
        const Rule* r = first_matching_rule(s);
        CHECK(r != nullptr && std::string(r->id) == "peer-tier");
        const Plan p = choose(qwen4(), t, cfg());
        CHECK(std::string(p.rule) == "peer-tier");
        CHECK(p.stages.size() == 1);
        CHECK(p.stages[0].devs == std::vector<int>({0}));   // the P40 runs every layer
        CHECK(p.stages[0].layer_begin == 0 && p.stages[0].layer_end == 40);
        CHECK(p.stages[0].within == CommKind::None && p.stages[0].handoff == CommKind::None);
        // the peers take kPeerHotShare's share: round(8 * 0.45) = 4 experts of every layer on the 1080,
        // over the host route (no P2P; host_gbs 0 -> the table's 15.75 default)
        CHECK(p.experts.size() == 40 * 8);
        int on_peer = 0;
        for (const ExpertHome& h : p.experts) {
            if (h.expert >= 4) {
                CHECK(h.dev == 1 && h.move == CommKind::HostBounce);
                ++on_peer;
            } else {
                CHECK(h.dev == 0 && h.move == CommKind::None);
            }
        }
        CHECK(on_peer == 40 * 4);
        // the cost: the step's activations to the peer and back, per layer, for the share PLACEMENT moves -
        // round(8 * 0.45) = 4 of 8 experts, the 0.5 they are (p9-exec-choose N2: the raw 0.45 prices a
        // placement this code never builds)
        const double per_layer = static_cast<double>(
            static_cast<uint64_t>(4096.0 * 1 * static_cast<double>(std::lround(8.0 * kPeerHotShare)) / 8.0));
        const double expect = 2.0 * (per_layer * 40) / (kHostBounceDefaultGbs * 1e9) * 1000.0;
        CHECK(close_to(p.stages[0].cost_ms, expect));
        CHECK(close_to(p.total_cost_ms, expect));
    }

    // ---- the fake NVLink box: one stage, EP over every card on NVLink ----
    {
        const TopologyFacts t = v100_nvlink();
        const TopoSummary s = summarize(t);
        CHECK(s.nvlink_all && s.n_sockets == 2 && s.socket_group == 2);
        const Rule* r = first_matching_rule(s);
        CHECK(r != nullptr && std::string(r->id) == "nvlink-flat");   // NVLink beats the socket shape
        const Plan p = choose(qwen4(), t, cfg());
        CHECK(std::string(p.rule) == "nvlink-flat");
        CHECK(p.stages.size() == 1);
        CHECK(p.stages[0].devs == std::vector<int>({0, 1, 2, 3}));
        CHECK(p.stages[0].layer_begin == 0 && p.stages[0].layer_end == 40);
        CHECK(p.stages[0].tp == 1 && p.stages[0].ep == 4);
        CHECK(p.stages[0].within == CommKind::Nvlink && p.stages[0].handoff == CommKind::None);
        // EP width 4: 2*(4-1)/4 = 1.5 of the step's bytes per layer, over the slowest NVLink pair (25 GB/s)
        const double expect = 4096.0 * 1.5 * 40 / (25.0 * 1e9) * 1000.0;   // 0.0098304 ms
        CHECK(close_to(p.stages[0].cost_ms, expect));
        CHECK(close_to(p.total_cost_ms, expect));
        CHECK(p.experts.size() == 40 * 8);
        for (const ExpertHome& h : p.experts)
            CHECK(h.dev == h.expert % 4 && h.move == CommKind::Nvlink);
    }

    // ---- the fake 8-card box: the same row, four stages (N-way by construction, PLAT-3) ----
    {
        const TopologyFacts t = eight_card();
        const TopoSummary s = summarize(t);
        CHECK(s.n == 8 && s.n_sockets == 4 && s.socket_group == 2 && s.p2p_local);
        const Plan p = choose(qwen4(), t, cfg());
        CHECK(std::string(p.rule) == "socket-pairs");
        CHECK(p.stages.size() == 4);
        const int expect_devs[4][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}};
        for (int i = 0; i < 4; ++i) {
            CHECK(p.stages[i].devs == std::vector<int>({expect_devs[i][0], expect_devs[i][1]}));
            CHECK(p.stages[i].layer_begin == i * 10 && p.stages[i].layer_end == (i + 1) * 10);
            CHECK(p.stages[i].tp == 1 && p.stages[i].ep == 2);
            CHECK(p.stages[i].within == CommKind::Peer);
            CHECK(p.stages[i].handoff == (i == 3 ? CommKind::None : CommKind::HostBounce));
        }
        const double within = 4096.0 * 10 / (10.0 * 1e9) * 1000.0;   // 0.004096 ms per stage
        const double hand = 4096.0 / (5.0 * 1e9) * 1000.0;           // 0.0008192 ms per boundary
        CHECK(close_to(p.total_cost_ms, 4 * within + 3 * hand));
        CHECK(p.experts.size() == 40 * 8);
    }

    // ---- the no-P2P default: a homogeneous box without P2P layer-splits ----
    {
        TopologyFacts t = mangonel();
        t.links.p2p_gbs.assign(4, std::vector<double>(4, 0.0));   // the pairs lose their P2P
        const TopoSummary s = summarize(t);
        CHECK(!s.any_p2p);
        const Rule* r = first_matching_rule(s);
        CHECK(r != nullptr && std::string(r->id) == "no-p2p-split");
        const Plan p = choose(qwen4(), t, cfg());
        CHECK(std::string(p.rule) == "no-p2p-split");
        CHECK(p.stages.size() == 4);                              // one card per stage
        CHECK(p.stages[0].devs == std::vector<int>({0}));
        CHECK(p.stages[0].layer_begin == 0 && p.stages[0].layer_end == 10);   // 40 over 4 equal cards
        for (const StagePlan& st : p.stages) {
            CHECK(st.tp == 1 && st.ep == 1 && st.within == CommKind::None);
        }
        CHECK(p.stages[0].handoff == CommKind::HostBounce);
        CHECK(close_to(p.total_cost_ms, 3 * 4096.0 / (5.0 * 1e9) * 1000.0));
    }

    // ---- the mixed default: comparable cards, with or without P2P, layer-split ----
    {
        TopologyFacts t;
        t.devices = {card(0, "Tesla P40", 24ull * GiB, -1, 6, 1), card(1, "Tesla V100", 16ull * GiB, -1, 7, 0)};
        t.links.p2p_gbs = {{0, 10.0}, {10.0, 0}};   // P2P between them
        t.links.host_gbs = 5.0;
        const TopoSummary s = summarize(t);
        CHECK(!s.homogeneous && !s.small_card && s.any_p2p);
        const Rule* r = first_matching_rule(s);
        CHECK(r != nullptr && std::string(r->id) == "mixed-split");
        const Plan p = choose(qwen4(), t, cfg());
        CHECK(std::string(p.rule) == "mixed-split");
        CHECK(p.stages.size() == 2);
        // the layers split proportional to the VRAM: 24/40 of them on the P40
        CHECK(p.stages[0].layer_begin == 0 && p.stages[0].layer_end == 24);
        CHECK(p.stages[1].layer_begin == 24 && p.stages[1].layer_end == 40);
        CHECK(p.stages[0].handoff == CommKind::Peer);   // the pair's own link
        CHECK(close_to(p.total_cost_ms, 4096.0 / (10.0 * 1e9) * 1000.0));
    }

    // ---- the conservative fallback: no row matched, the layer split answers anyway (PLAT-5) ----
    {
        TopologyFacts t;
        t.devices = {card(0, "Tesla T4", 15ull * GiB, 0, 7, 5), card(1, "Tesla T4", 15ull * GiB, 1, 7, 5),
                     card(2, "Tesla T4", 15ull * GiB, 1, 7, 5)};
        t.links.p2p_gbs = {{0, 10.0, 0}, {10.0, 0, 0}, {0, 0, 0}};   // P2P across the sockets' boundary
        t.links.host_gbs = 5.0;
        const TopoSummary s = summarize(t);
        CHECK(s.n_sockets == 2 && s.socket_group == 0 && !s.p2p_local);   // uneven, and P2P crosses sockets
        CHECK(first_matching_rule(s) == nullptr);
        const Plan p = choose(qwen4(), t, cfg());
        CHECK(std::string(p.rule) == kFallbackRuleId);
        CHECK(p.stages.size() == 3);
        CHECK(p.stages[0].layer_end == 13 && p.stages[1].layer_end == 26 && p.stages[2].layer_end == 40);
        CHECK(p.stages[0].handoff == CommKind::Peer);       // 0 -> 1 has the P2P
        CHECK(p.stages[1].handoff == CommKind::HostBounce); // 1 -> 2 does not
        CHECK(close_to(p.total_cost_ms, 4096.0 / (10.0 * 1e9) * 1000.0 + 4096.0 / (5.0 * 1e9) * 1000.0));
    }

    // ---- the edges: no cards, no layers, more stages than layers ----
    {
        const Plan p = choose(qwen4(), TopologyFacts(), cfg());
        CHECK(std::string(p.rule) == kFallbackRuleId);
        CHECK(p.stages.empty() && p.experts.empty() && close_to(p.total_cost_ms, 0.0));
        CHECK(!p.notes.empty());

        TopologyFacts two = mortar();
        two.devices.push_back(card(1, "AMD Radeon RX 9070 XT", 16ull * GiB, -1, 0, 0));
        ModelShape tiny = qwen4();
        tiny.n_layers = 1;
        const Plan pt = choose(tiny, two, cfg());   // two cards, one layer: the split still answers
        CHECK(pt.stages.size() == 2);
        CHECK(pt.stages[0].layer_end == 1 && pt.stages[1].layer_begin == 1 && pt.stages[1].layer_end == 1);

        // split_layers' own edges (the detail namespace, pinned through the plan above and here): the cuts
        // are the END layers of every stage but the last (weights.size() - 1 of them), rising, each stage
        // at least one layer while the layers last
        CHECK(detail::split_layers(0, {1, 1}).empty());
        CHECK(detail::split_layers(10, {}).empty());
        const std::vector<int> over = detail::split_layers(2, {5, 5, 5});
        CHECK(over.size() == 2 && over[0] == 1 && over[1] == 2);
        const std::vector<int> even = detail::split_layers(40, {1, 1, 1});
        CHECK(even.size() == 2 && even[0] == 13 && even[1] == 26);
    }

    // ---- the words: comm names, the plan's one-line form ----
    {
        CHECK(std::string(comm_name(CommKind::None)) == "none");
        CHECK(std::string(comm_name(CommKind::Nvlink)) == "nvlink");
        CHECK(std::string(comm_name(CommKind::Peer)) == "peer");
        CHECK(std::string(comm_name(CommKind::HostBounce)) == "host-bounce");
        const Plan p = choose(qwen4(), mangonel(), cfg());
        const std::string s = to_string(p);
        CHECK(s.find("rule=socket-pairs") != std::string::npos);
        CHECK(s.find("stages=2") != std::string::npos);
        CHECK(s.find("within=peer") != std::string::npos);
        CHECK(s.find("handoff=host-bounce") != std::string::npos);
        CHECK(s.find("total=") != std::string::npos);
    }

    if (fails) {
        std::fprintf(stderr, "exec_choose_test: %d of %ld checks FAILED\n", fails, checks);
        return 1;
    }
    std::printf("exec_choose_test: %ld checks OK\n", checks);
    return 0;
}