// runtime/exec/include/saguaro/exec/choose.hpp - exec::choose (PLAN-migration P9 item 1; ARCH 6's
// `Plan choose(const model::ModelSpec&, const Topology&, const config::Resolved&)`, pure and property-tested):
// the one parallel plan for every engine.  Facts in (facts.hpp), the measured rules walked as data
// (rules.hpp), a plan out (plan.hpp): the layer split / tensor parallel / expert parallel per card set, the
// link each step's traffic takes (NVLink, P2P on one socket, the host bounce across sockets, none), and the
// expected per-step cost from the probed bandwidths.
//
// The cost model, in one paragraph: every step moves activations of `hidden * act_bytes * batch` bytes.  A
// width-w tensor parallel inside a stage all-reduces that per layer, ring-style, 2*(w-1)/w of it per layer;
// a width-w expert parallel all-to-all's 2*(w-1)/w of it per layer (tokens out to the peers, results back);
// a stage hand-off moves it once per boundary; a peer-tier expert move moves it twice (to the peer and back)
// per layer for the peer's share of the hot pairs (kPeerHotShare, SAGUARO_PEER_HOT's measured 0.45).  Each
// figure divides by the link the facts give it - the stage's slowest within link, the hand-off pair's own
// link, the host ring's measured (or table-default) bandwidth - in decimal GB/s (1e9 B/s), and the sum is
// the plan's expected per-step cost in milliseconds.  Compute time is not modelled: the plan compares
// placements by their communication, the way the engine's own split search prices a decode window.
//
// The design is N-way by construction (PLAT-3): the card count, the socket groups and the link matrix are
// all facts, so mangonel's 2+2, the fake 8-card box and an NVLink V100 box are five different inputs to one
// chooser, not five choosers.  sm_70 and older are kept (PLAT-1): nothing here reads a capability except to
// compare cards with each other - the toolchain split (PLAT-6) is the caller's.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "saguaro/exec/facts.hpp"
#include "saguaro/exec/plan.hpp"
#include "saguaro/exec/rules.hpp"

namespace saguaro::exec {

/// SAGUARO_PEER_HOT's measured default (generate.cpp:5927: "default 0.45 (measured: 0.3-0.6 all better
/// than 0; 0 = off)"): the share of a layer's hot expert pairs the peer card(s) compute in a peer-tier plan.
inline constexpr double kPeerHotShare = 0.45;

/// The host bounce's stand-in bandwidth when the probe measured none: the tree's measured PCIe 3.0 x16
/// figure (saguaro_qfn/core/pcie_fast_link.hpp:11, "~15.75 GB/s") - the slowest link a production host's cards
/// hang off, so the estimate stays honest on every box until the probe fills LinkFacts::host_gbs.
inline constexpr double kHostBounceDefaultGbs = 15.75;

inline const char* comm_name(CommKind k) {
    switch (k) {
        case CommKind::None: return "none";
        case CommKind::Nvlink: return "nvlink";
        case CommKind::Peer: return "peer";
        case CommKind::HostBounce: return "host-bounce";
    }
    return "?";
}

// ---- the summary (facts.hpp's TopoSummary) ----------------------------------------------------------------

namespace detail {

/// A pair's link bandwidth from a matrix indexed by DEVICE ID (GB/s, decimal): the larger of the two
/// directions, 0 when the pair is absent from the matrix or measures nothing.  The probe fills the matrix
/// by device id (facts.hpp); a negative or out-of-range id reads 0 - the conservative "no link".
inline double pair_bw(const std::vector<std::vector<double>>& m, int a, int b) {
    double v = 0;
    if (a >= 0 && b >= 0 && a < static_cast<int>(m.size()) && b < static_cast<int>(m[a].size())) v = m[a][b];
    if (a >= 0 && b >= 0 && b < static_cast<int>(m.size()) && a < static_cast<int>(m[b].size()))
        v = std::max(v, m[b][a]);
    return v;
}

}  // namespace detail

inline TopoSummary summarize(const TopologyFacts& topo) {
    TopoSummary s;
    const auto& devs = topo.devices;
    s.n = static_cast<int>(devs.size());
    for (const DeviceFact& d : devs) {
        s.min_vram = s.max_vram = d.vram_bytes;
        break;
    }
    for (const DeviceFact& d : devs) {
        s.min_vram = std::min(s.min_vram, d.vram_bytes);
        s.max_vram = std::max(s.max_vram, d.vram_bytes);
    }
    if (s.n > 0) {
        const DeviceFact& d0 = devs[0];
        s.homogeneous = true;
        for (const DeviceFact& d : devs)
            if (d.name != d0.name || d.vram_bytes != d0.vram_bytes || d.cc_major != d0.cc_major ||
                d.cc_minor != d0.cc_minor) {
                s.homogeneous = false;
                break;
            }
        s.small_card = s.min_vram < kPeerTierVramRatio * static_cast<double>(s.max_vram);
    }
    // The socket groups: cards by NUMA node; the unplaced (node < 0) pool into ONE group - a P2P pair the
    // probe can reach sits on one root complex whatever the probe's NUMA reading says, so unplaced cards
    // that can reach each other are one group, and the rest of the unplaced stay with them (conservative:
    // one group, never several single-card ones that would read as "uneven").
    std::vector<std::vector<int>> groups;
    std::vector<long> keys;
    auto group_of = [&](const DeviceFact& d) -> std::vector<int>* {
        for (size_t g = 0; g < groups.size(); ++g)
            if (keys[g] == (d.numa_node < 0 ? -1 : static_cast<long>(d.numa_node))) return &groups[g];
        groups.push_back({});
        keys.push_back(d.numa_node < 0 ? -1 : static_cast<long>(d.numa_node));
        return &groups.back();
    };
    for (const DeviceFact& d : devs) group_of(d)->push_back(d.id);
    s.n_sockets = static_cast<int>(groups.size());
    if (s.n_sockets == 0) s.n_sockets = 1;   // no cards: one empty "socket", so the rules see n = 0
    int group = groups.empty() ? 0 : static_cast<int>(groups[0].size());
    s.socket_group = group;
    for (const auto& g : groups)
        if (static_cast<int>(g.size()) != group) { s.socket_group = 0; break; }
    if (s.socket_group > 0 && s.socket_group < 2) s.socket_group = 0;   // a group of one is not a pair
    // The links: a pair has P2P / NVLink when either direction measures it (the probe fills both ways or
    // neither; pair_bw keeps the summary honest if it fills one).
    s.nvlink_all = s.n >= 2;
    for (size_t i = 0; i < devs.size() && s.nvlink_all; ++i)
        for (size_t j = i + 1; j < devs.size(); ++j) {
            if (detail::pair_bw(topo.links.p2p_gbs, devs[i].id, devs[j].id) > 0) s.any_p2p = true;
            if (detail::pair_bw(topo.links.nvlink_gbs, devs[i].id, devs[j].id) <= 0) s.nvlink_all = false;
        }
    // P2P confined within sockets: no pair across two groups has P2P.
    s.p2p_local = true;
    for (size_t i = 0; i < devs.size() && s.p2p_local; ++i)
        for (size_t j = i + 1; j < devs.size(); ++j) {
            if (detail::pair_bw(topo.links.p2p_gbs, devs[i].id, devs[j].id) <= 0) continue;
            // find the groups' indices
            int gi = -1, gj = -1;
            for (size_t g = 0; g < groups.size(); ++g) {
                for (int id : groups[g]) {
                    if (id == devs[i].id) gi = static_cast<int>(g);
                    if (id == devs[j].id) gj = static_cast<int>(g);
                }
            }
            if (gi >= 0 && gj >= 0 && gi != gj) s.p2p_local = false;
        }
    return s;
}

// ---- the chooser -------------------------------------------------------------------------------------------

namespace detail {

/// The stage's within link's bandwidth: the slowest pair the stage's cards measure (GB/s, decimal), or 0.
inline double group_bw(const TopologyFacts& t, const std::vector<int>& devs) {
    double bw = 1e300;
    for (size_t i = 0; i < devs.size(); ++i)
        for (size_t j = i + 1; j < devs.size(); ++j)
            bw = std::min(bw, pair_bw(t.links.p2p_gbs, devs[i], devs[j]));
    return bw > 1e299 ? 0 : bw;
}

/// The hand-off pair's link: P2P where the facts show it, the host bounce otherwise (ARCH 6: "HostBounceComm
/// (pinned host ring across sockets or without P2P)").
inline CommKind handoff_comm(const TopologyFacts& t, int a, int b, double* gbs) {
    const double v = pair_bw(t.links.p2p_gbs, a, b);
    if (v > 0) {
        *gbs = v;
        return CommKind::Peer;
    }
    *gbs = t.links.host_gbs > 0 ? t.links.host_gbs : kHostBounceDefaultGbs;
    return CommKind::HostBounce;
}

/// Milliseconds for `bytes` over a `gbs`-GB/s (decimal) link; 0 when the link or the bytes are 0.
inline double ms(uint64_t bytes, double gbs) {
    if (bytes == 0 || gbs <= 0) return 0;
    return static_cast<double>(bytes) / (gbs * 1e9) * 1000.0;
}

/// The per-layer collectives' bytes for a width-w group over a step of `batch` tokens: ring all-reduce for
/// TP, all-to-all for EP - both 2*(w-1)/w of the step's activation bytes.
inline double within_ms(int w, uint64_t act_bytes, int batch, int layers, double gbs) {
    if (w <= 1 || layers <= 0) return 0;
    const double frac = 2.0 * static_cast<double>(w - 1) / static_cast<double>(w);
    const uint64_t per_layer = static_cast<uint64_t>(static_cast<double>(act_bytes) * frac * batch);
    return ms(per_layer * static_cast<uint64_t>(layers), gbs);
}

/// Split `n_layers` over the stages proportionally to their `weights` (the cards' VRAM), every stage at
/// least one layer, the sum exact; even when the weights are equal (the identical-card case).
inline std::vector<int> split_layers(int n_layers, const std::vector<uint64_t>& weights) {
    std::vector<int> cuts;
    if (n_layers <= 0 || weights.empty()) return cuts;
    if (static_cast<int>(weights.size()) >= n_layers) {   // more stages than layers: one layer each, the rest empty
        cuts.assign(weights.size() - 1, 0);
        for (size_t i = 0; i + 1 < weights.size(); ++i)
            cuts[i] = std::min(static_cast<int>(i) + 1, n_layers);
        return cuts;
    }
    uint64_t total = 0;
    for (uint64_t w : weights) total += w;
    if (total == 0) {   // no figures: even
        for (size_t i = 1; i < weights.size(); ++i)
            cuts.push_back(static_cast<int>(static_cast<double>(n_layers) * i / weights.size()));
        return cuts;
    }
    uint64_t acc = 0;
    for (size_t i = 0; i + 1 < weights.size(); ++i) {
        acc += weights[i];
        int64_t at = static_cast<int64_t>(static_cast<double>(n_layers) * acc / total);
        at = std::max<int64_t>(at, static_cast<int64_t>(i) + 1);                       // rising, >= 1 per stage
        at = std::min<int64_t>(at, n_layers - static_cast<int64_t>(weights.size() - i));  // leave >= 1 for the rest
        cuts.push_back(static_cast<int>(at));
    }
    return cuts;
}

}  // namespace detail

/// The plan (ARCH 6's choose, narrowed to what P9 item 1 lands): pure, no I/O, no refusal.
inline Plan choose(const ModelShape& model, const TopologyFacts& topo, const ChooseConfig& cfg) {
    Plan plan;
    const TopoSummary s = summarize(topo);
    const Rule* hit = first_matching_rule(s);
    plan.rule = hit ? hit->id : kFallbackRuleId;
    const auto& devs = topo.devices;
    const int n = s.n;
    if (n == 0) {
        plan.notes.push_back("no cards: nothing to place");
        return plan;
    }
    const uint64_t act_bytes = model.hidden * model.act_bytes;
    const int batch = cfg.batch > 0 ? cfg.batch : 1;

    auto add_stage = [&](const std::vector<int>& stage_devs, int lb, int le, int tp, int ep, CommKind within) {
        StagePlan st;
        st.devs = stage_devs;
        st.layer_begin = lb;
        st.layer_end = le;
        st.tp = tp;
        st.ep = ep;
        st.within = within;
        plan.stages.push_back(st);
        return static_cast<size_t>(plan.stages.size() - 1);
    };

    // The expert homes (ARCH 6's ExpertHome): EP distributes a layer's experts over the stage's cards
    // (expert e -> devs[e % ep], moving over the stage's within link); a TP stage shards them (dev = -1: no
    // single home); a single-card stage keeps them on its card.  The peer tier places its own homes (below).
    auto expert_homes = [&](size_t stage_idx) {
        if (!model.moe()) return;
        const StagePlan& st = plan.stages[stage_idx];
        for (int l = st.layer_begin; l < st.layer_end; ++l)
            for (int e = 0; e < model.n_experts; ++e) {
                ExpertHome h;
                h.layer = l;
                h.expert = e;
                if (st.ep > 1) {
                    h.dev = st.devs[static_cast<size_t>(e) % st.devs.size()];
                    h.move = st.within;
                } else if (st.tp > 1) {
                    h.dev = -1;   // TP-sharded across the stage's cards
                } else {
                    h.dev = st.devs.empty() ? -1 : st.devs[0];
                }
                plan.experts.push_back(h);
            }
    };

    switch (hit ? hit->mode : Mode::LayerSplit) {
        case Mode::Single: {
            add_stage({devs[0].id}, 0, model.n_layers, 1, 1, CommKind::None);
            expert_homes(0);
            plan.notes.push_back("one card: no Comm (ARCH 6)");
            break;
        }
        case Mode::FlatAll: {
            std::vector<int> all;
            for (const DeviceFact& d : devs) all.push_back(d.id);
            double bw = 1e300;
            for (size_t i = 0; i < all.size(); ++i)
                for (size_t j = i + 1; j < all.size(); ++j)
                    bw = std::min(bw, detail::pair_bw(topo.links.nvlink_gbs, all[i], all[j]));
            if (bw > 1e299) bw = 0;
            const int w = model.moe() && cfg.allow_ep ? n
                          : cfg.allow_tp ? std::min(n, cfg.tp_cap > 0 ? cfg.tp_cap : n) : 1;
            const size_t si = add_stage(all, 0, model.n_layers, model.moe() && cfg.allow_ep ? 1 : w,
                                        model.moe() && cfg.allow_ep ? w : 1, CommKind::Nvlink);
            expert_homes(si);
            plan.stages[si].cost_ms = detail::within_ms(w, act_bytes, batch, model.n_layers, bw);
            plan.notes.push_back("NVLink box: the collectives span every card over NVLink (ARCH 6)");
            break;
        }
        case Mode::SocketPairs: {
            // One stage per socket group; the layers split across the groups proportionally to the groups'
            // total VRAM; within a group the width is the group's card count (EP for an MoE when allowed,
            // TP otherwise); across groups the hand-off takes the pair's own link - the host bounce, since
            // the rule matched P2P-only-within-sockets.
            std::vector<std::vector<int>> groups;
            std::vector<long> keys;
            for (const DeviceFact& d : devs) {
                const long key = d.numa_node < 0 ? -1 : static_cast<long>(d.numa_node);
                size_t g = 0;
                for (; g < groups.size(); ++g)
                    if (keys[g] == key) break;
                if (g == groups.size()) {
                    groups.push_back({});
                    keys.push_back(key);
                }
                groups[g].push_back(d.id);
            }
            std::vector<uint64_t> weights;
            for (const auto& g : groups) {
                uint64_t v = 0;
                for (int id : g)
                    for (const DeviceFact& d : devs)
                        if (d.id == id) v += d.vram_bytes;
                weights.push_back(v);
            }
            const std::vector<int> cuts = detail::split_layers(model.n_layers, weights);
            int prev = 0;
            for (size_t g = 0; g < groups.size(); ++g) {
                const int le = g < cuts.size() ? cuts[g] : model.n_layers;
                const bool moe_ep = model.moe() && cfg.allow_ep;
                int tp = 1, ep = 1;
                if (moe_ep) ep = static_cast<int>(groups[g].size());
                else if (cfg.allow_tp) tp = std::min(static_cast<int>(groups[g].size()),
                                                     cfg.tp_cap > 0 ? cfg.tp_cap : static_cast<int>(groups[g].size()));
                const double bw = detail::group_bw(topo, groups[g]);
                const size_t si = add_stage(groups[g], prev, le, tp, ep, bw > 0 ? CommKind::Peer : CommKind::HostBounce);
                expert_homes(si);
                plan.stages[si].cost_ms = detail::within_ms(moe_ep ? ep : tp, act_bytes, batch, le - prev, bw);
                prev = le;
            }
            // The hand-offs: stage i's last card to stage i+1's first, on the pair's own link.
            for (size_t g = 0; g + 1 < plan.stages.size(); ++g) {
                double hb = 0;
                const CommKind k = detail::handoff_comm(topo, plan.stages[g].devs.back(),
                                                        plan.stages[g + 1].devs.front(), &hb);
                plan.stages[g].handoff = k;
                plan.stages[g].cost_ms += detail::ms(act_bytes * batch, hb);
            }
            plan.notes.push_back("stages go across sockets; TP/EP stay within a socket pair (ARCH 6, "
                                 "two-plus-two-concurrency)");
            break;
        }
        case Mode::PeerTier: {
            // The largest card runs every layer; every other card is a peer expert tier over its own best
            // link (the host bounce without P2P - Paul's 1080).  The peers take kPeerHotShare's share of
            // each layer's experts (SAGUARO_PEER_HOT's measured figure), spread over the peer cards.
            size_t main = 0;
            for (size_t i = 1; i < devs.size(); ++i)
                if (devs[i].vram_bytes > devs[main].vram_bytes) main = i;
            std::vector<int> peers;
            for (size_t i = 0; i < devs.size(); ++i)
                if (i != main) peers.push_back(devs[i].id);
            const size_t si = add_stage({devs[main].id}, 0, model.n_layers, 1, 1, CommKind::None);
            if (model.moe() && !peers.empty()) {
                const int on_peer =
                    static_cast<int>(std::lround(static_cast<double>(model.n_experts) * kPeerHotShare));
                // Each peer's own link: P2P where the facts show it, the host bounce otherwise.
                std::vector<CommKind> peer_kind(peers.size(), CommKind::None);
                std::vector<double> peer_bw(peers.size(), 0);
                double worst = 1e300;
                for (size_t p = 0; p < peers.size(); ++p) {
                    peer_kind[p] = detail::handoff_comm(topo, devs[main].id, peers[p], &peer_bw[p]);
                    worst = std::min(worst, peer_bw[p]);
                }
                for (int l = 0; l < model.n_layers; ++l)
                    for (int e = 0; e < model.n_experts; ++e) {
                        ExpertHome h;
                        h.layer = l;
                        h.expert = e;
                        const bool to_peer = e >= model.n_experts - on_peer;
                        const size_t p = static_cast<size_t>(e) % peers.size();
                        h.dev = to_peer ? peers[p] : devs[main].id;
                        h.move = to_peer ? peer_kind[p] : CommKind::None;
                        plan.experts.push_back(h);
                    }
                // The peer move's cost: the step's activations to the peer and back, per layer, for the
                // share placement actually moves - on_peer of n_experts, the rounded figure above - at the
                // slowest peer link.  (p9-exec-choose N2: pricing the raw 0.45 misprices every model whose
                // expert count does not divide evenly - Paul's 1080 holds 4 of 8, a 0.5 share - a cost for
                // a placement this code never builds; moe() above guarantees n_experts > 0)
                const uint64_t per_layer = static_cast<uint64_t>(
                    static_cast<double>(act_bytes) * batch * static_cast<double>(on_peer) / model.n_experts);
                plan.stages[si].cost_ms =
                    2.0 * detail::ms(per_layer * static_cast<uint64_t>(model.n_layers), worst);
                plan.notes.push_back("the small card is a peer expert tier (SAGUARO_PEER_HOT's measured "
                                     "0.45 hot-pair share), over the host route without P2P");
            } else {
                expert_homes(si);
            }
            break;
        }
        case Mode::LayerSplit:
        default: {
            // One card per stage (the fallback's shape too): the layers split proportionally to the cards'
            // VRAM; no collectives; every hand-off on the pair's own link - P2P where it exists, the host
            // bounce across sockets or without it.
            std::vector<uint64_t> weights;
            for (const DeviceFact& d : devs) weights.push_back(d.vram_bytes);
            const std::vector<int> cuts = detail::split_layers(model.n_layers, weights);
            int prev = 0;
            for (size_t i = 0; i < devs.size(); ++i) {
                const int le = i < cuts.size() ? cuts[i] : model.n_layers;
                const size_t si = add_stage({devs[i].id}, prev, le, 1, 1, CommKind::None);
                expert_homes(si);
                prev = le;
            }
            for (size_t i = 0; i + 1 < plan.stages.size(); ++i) {
                double hb = 0;
                const CommKind k = detail::handoff_comm(topo, plan.stages[i].devs[0], plan.stages[i + 1].devs[0], &hb);
                plan.stages[i].handoff = k;
                plan.stages[i].cost_ms += detail::ms(act_bytes * batch, hb);
            }
            plan.notes.push_back(hit
                                     ? std::string("layer split: the default for a mixed or no-P2P box (") + hit->id + ")"
                                     : std::string("layer split: the conservative default (no measured rule matched)"));
            break;
        }
    }

    for (const StagePlan& st : plan.stages) plan.total_cost_ms += st.cost_ms;
    return plan;
}

/// The plan's one-line form (the load line's words, and the tests' pin).
inline std::string to_string(const Plan& p) {
    std::string s = "exec plan: rule=";
    s += p.rule;
    s += " stages=";
    s += std::to_string(p.stages.size());
    for (const StagePlan& st : p.stages) {
        s += " [devs";
        for (int d : st.devs) { s += ","; s += std::to_string(d); }
        s += " layers " + std::to_string(st.layer_begin) + "-" + std::to_string(st.layer_end);
        s += " tp=" + std::to_string(st.tp) + " ep=" + std::to_string(st.ep);
        s += " within=" + std::string(comm_name(st.within));
        s += " handoff=" + std::string(comm_name(st.handoff));
        char buf[32];
        std::snprintf(buf, sizeof buf, " %.3fms", st.cost_ms);
        s += buf;
        s += "]";
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, " total=%.3fms", p.total_cost_ms);
    s += buf;
    return s;
}

}  // namespace saguaro::exec