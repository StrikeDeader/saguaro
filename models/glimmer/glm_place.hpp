// models/glimmer/glm_place.hpp - the Muse Glimmer family's placement (PLAN-glimmer GL1.2; ARCH 6; Q6 / Q7 / Q8).
//
// Pure: geometry + an exec::Plan (or a layout row and the topology facts) in, the family's placement out -
// which card runs which layers, which Q / K/V heads, which FFN rows and which vocab rows, which FFN rows the
// CPU computes, where the drafter and the vision loan sit - plus the per-card memory arithmetic the fit and
// the planner read.  No allocation, no device: glm_model.cpp binds a placement, the tests and `--plan` price
// one.  The design follows QFN's (engines/qfn: the layer split's stage per card set, decided from the facts
// before load - split_rules.hpp / src/exec/split_search.cpp; the K/V window + host tier per conversation -
// kv_stream.hpp, window_plan.hpp) and the runtime's exec::choose (runtime/exec/choose.hpp); QFN has no tensor
// parallel and no dense CPU slice, so those two are the family's own (GL0.6's split, GL0.8's slice) - QFN
// has no answer there and none is claimed.
//
// THE LAYOUTS (Q6): single card; layer split (one card a stage, the activations handed across); TP over one
// card set (TP2 in a pair, TP4 over all four - its collectives cross the sockets, Q7's HostBounce half);
// TP2 x 2 stages (TP inside each socket pair, a stage a socket - exec::choose's socket-pairs answer for
// mangonel).  Every member of a TP group holds the cut GL0.6 defines (kernels/glm_tp.hpp): Q heads cut
// whole, a K/V head never cut (replicated whole when tp > n_kv - TP4's two cards a head), the attention's
// q / gate / k / v and the FFN's gate / up column-split, o / down row-split, two all-reduces a layer.  The
// FFN cut here is NOT glm_tp_plan's equal n_ff / tp: every cut point is aligned to the down projection's
// block (Q4_K's 256: the 30B's 19,968 / 4 = 4,992 would cross a super-block - the loader re-block GL0.6
// left open is avoided by cutting at block edges instead; 78 super-blocks over 4 cards = 20/20/19/19), which
// also makes every cut a multiple of 32 (a q8_1 block).  The vocab is cut over the last stage's members.
//
// THE CPU SLICE (Q8): on a stage of one card, FFN rows [cpu_j0, ffn) of every layer run on the CPU
// (kernels/cpu_slice.hpp) beside the card's [0, cpu_j0), joined at the down projection's sum (member order
// card, cpu).  The share comes from the planner (plan_cpu_rows): the least share that lets the card hold
// its weights beside the guaranteed K/V, never below the layout row's floor (mortar (a) 10 %, (b) 25 %), in
// whole down blocks (int-gl0b's M1: ffn_share_q needs multiples of 32 - a block edge is one).
//
// THE STATE PARTS under a placement: every member holds its own share of the conversation's state - the
// global layers of its layer range x its K/V heads (kv_global, per cell; host tier below `split`, the VRAM
// window above) and the local layers' rings (kv_local, fixed) - so the declaration lists the parts per member,
// member-major: [kv_global m0, kv_local m0, kv_global m1, kv_local m1, ...], then drafter_kv on the drafter's
// card.  One member is exactly glm_spec.hpp's kPart* order; a save is tied to its placement (QFN's layout
// slot identity).
#pragma once

#include "saguaro/exec/choose.hpp"
#include "saguaro/exec/comm.hpp"

#include "glimmer/kernels/glm_store.hpp"
#include "glimmer/loader/gguf_loader.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

namespace saguaro::model::glimmer {

namespace gl = ::glimmer::loader;
using saguaro::exec::CommKind;

enum class GlmLayout { single, layer_split, tp, tp_stages };

inline const char* layout_name(GlmLayout l) {
    switch (l) {
        case GlmLayout::single: return "single";
        case GlmLayout::layer_split: return "layer-split";
        case GlmLayout::tp: return "tp";
        case GlmLayout::tp_stages: return "tp-stages";
    }
    return "?";
}

// One card's share of the model.
struct GlmMember {
    int dev = 0;              // the engine's device index (exec's)
    int stage = 0;
    int rank = 0;             // within the stage's TP group
    int tp = 1;               // the stage's TP width
    int64_t layer_begin = 0, layer_end = 0;
    int64_t q0 = 0, q_n = 0;  // q / gate rows (the member's Q heads x head_dim), o_proj's input columns
    int64_t heads = 0;        // q_n / head_dim
    int64_t kv0 = 0, kv_n = 0;   // the K/V heads [kv0, kv0 + kv_n) (rows kv0 * head_dim ..)
    int64_t f0 = 0, f_n = 0;  // the card's FFN rows (gate / up rows, down columns)
    int64_t v0 = 0, v_n = 0;  // the head's vocab rows (v_n 0: not a head member)
};

struct GlmStage {
    std::vector<int> members;   // indices into GlmPlacement::members, rank order
    int64_t layer_begin = 0, layer_end = 0;
    int tp = 1;
    CommKind within = CommKind::None;
    CommKind handoff = CommKind::None;   // to the next stage
};

struct GlmPlacement {
    GlmLayout layout = GlmLayout::single;
    std::string row;                     // the layout row id (glm_layout_rows), or "exec:<rule>"
    std::vector<GlmStage> stages;
    std::vector<GlmMember> members;
    int64_t cpu_j0 = 0, cpu_j1 = 0;      // the CPU's FFN rows (single-card stages only); empty: no slice
    int64_t host_ffn = 0;                // FFN matrices a lone card reads from pinned host memory (host_ffn_at's)
    int drafter_member = -1;             // the drafter's card (-1: no drafter)
    int vision_member = -1;              // the card that takes the vision activation loan during an encode
    bool cpu_slice() const { return cpu_j1 > cpu_j0; }
    int n() const { return (int) members.size(); }
    int member_of_layer(int64_t il) const {
        for (const GlmStage& s : stages)
            if (il >= s.layer_begin && il < s.layer_end) return s.members.front();
        return -1;
    }
};

// Whether matrix k (up 0, gate 1, down 2) of layer il is one of the `n` in host memory: spread evenly over the layers.
inline bool host_ffn_at(int64_t n, int64_t all, int64_t i) { return n > 0 && (i + 1) * n / all > i * n / all; }
inline bool host_ffn_at(int64_t n, int64_t n_layer, int64_t il, int k) { return host_ffn_at(n, 3 * n_layer, 3 * il + k); }
// What one takes on the card, allocated by itself: whole 2 MiB pages.
inline uint64_t held_slot_bytes(uint64_t b) { return (b + (2u << 20) - 1) >> 21 << 21; }

// The parts' indices under a placement (member-major; one member = glm_spec.hpp's kPart*).
inline int part_global(int member) { return 2 * member; }
inline int part_local(int member) { return 2 * member + 1; }
inline int part_drafter(const GlmPlacement& p) { return 2 * p.n(); }

// ---- the cuts -------------------------------------------------------------------------------------------

// `n` cut into `parts` contiguous pieces at multiples of `align` (the last piece takes the remainder);
// the pieces differ by at most one align unit.  Empty when n is not a multiple of align or parts > n/align.
inline std::vector<int64_t> aligned_cuts(int64_t n, int64_t parts, int64_t align) {
    std::vector<int64_t> c;
    if (parts < 1 || align < 1 || n % align != 0 || n / align < parts) return c;
    const int64_t units = n / align;
    int64_t at = 0;
    c.push_back(0);
    for (int64_t i = 0; i < parts; ++i) {
        at += units / parts + (i < units % parts ? 1 : 0);
        c.push_back(at * align);
    }
    return c;   // parts + 1 edges
}

// The FFN cut's alignment: the down projection's block (its reduction axis is n_ff) and a q8_1 block.
inline int64_t ffn_align(int down_block_elems) { return std::lcm<int64_t>(std::max(1, down_block_elems), 32); }

struct GlmPlaceOpts {
    int64_t ffn_align = 32;       // ffn_align(the down weight's block)
    int64_t cpu_rows = 0;         // the CPU slice's FFN rows (a multiple of ffn_align; single-card stages)
    bool drafter = false;         // place the drafter (on the last stage's rank 0)
    std::string row;              // the layout row id the placement came from
};

// The placement from an exec::Plan (choose()'s answer, or a layout row's - row_plan below).  Empty string
// on success, else the refusal's words (PLAT-5: the caller names it).
inline std::string place(const gl::Geometry& g, const exec::Plan& plan, const GlmPlaceOpts& o, GlmPlacement* out) {
    GlmPlacement p;
    p.row = o.row.empty() ? std::string("exec:") + plan.rule : o.row;
    if (plan.stages.empty()) return "the exec plan has no stage";
    if (g.n_layer < 1 || g.n_head < 1 || g.n_kv < 1 || g.head_dim < 1 || g.ffn < 1 || g.vocab < 1)
        return "the geometry is empty";
    int64_t prev = 0;
    bool any_tp = false;
    for (size_t si = 0; si < plan.stages.size(); ++si) {
        const exec::StagePlan& sp = plan.stages[si];
        if (sp.layer_begin != prev || sp.layer_end <= sp.layer_begin)
            return "stage " + std::to_string(si) + " does not continue the layers (" + std::to_string(sp.layer_begin) +
                   "-" + std::to_string(sp.layer_end) + " after " + std::to_string(prev) + ")";
        if (sp.ep > 1) return "a dense family has no expert parallel (stage " + std::to_string(si) + ")";
        const int tp = std::max(1, sp.tp);
        if ((int) sp.devs.size() != tp)
            return "stage " + std::to_string(si) + " has " + std::to_string(sp.devs.size()) + " cards for tp " +
                   std::to_string(tp) + " (a stage's cards are its TP group)";
        if (g.n_head % tp != 0) return "tp " + std::to_string(tp) + " does not cut the " + std::to_string(g.n_head) + " Q heads";
        if (g.n_kv % tp != 0 && tp % g.n_kv != 0)
            return "tp " + std::to_string(tp) + " neither cuts nor replicates the " + std::to_string(g.n_kv) + " K/V heads";
        const std::vector<int64_t> fc = aligned_cuts(g.ffn, tp, o.ffn_align);
        if (fc.empty()) return "the FFN (" + std::to_string(g.ffn) + ") has no " + std::to_string(tp) + "-way cut at " +
                               std::to_string(o.ffn_align);
        GlmStage st;
        st.layer_begin = sp.layer_begin;
        st.layer_end = sp.layer_end;
        st.tp = tp;
        st.within = tp > 1 ? (sp.within == CommKind::None ? CommKind::Peer : sp.within) : CommKind::None;
        st.handoff = sp.handoff;
        const bool last = si + 1 == plan.stages.size();
        const int64_t hl = g.n_head / tp;
        for (int r = 0; r < tp; ++r) {
            GlmMember m;
            m.dev = sp.devs[(size_t) r];
            m.stage = (int) si;
            m.rank = r;
            m.tp = tp;
            m.layer_begin = sp.layer_begin;
            m.layer_end = sp.layer_end;
            m.heads = hl;
            m.q0 = r * hl * g.head_dim;
            m.q_n = hl * g.head_dim;
            if (g.n_kv % tp == 0) {
                m.kv_n = g.n_kv / tp;
                m.kv0 = r * m.kv_n;
            } else {
                m.kv_n = 1;
                m.kv0 = r / (tp / g.n_kv);
            }
            m.f0 = fc[(size_t) r];
            m.f_n = fc[(size_t) r + 1] - fc[(size_t) r];
            if (last) {
                const int64_t vb = g.vocab / tp, vr = g.vocab % tp;
                m.v0 = r * vb + std::min<int64_t>(r, vr);
                m.v_n = vb + (r < vr ? 1 : 0);
            }
            st.members.push_back((int) p.members.size());
            p.members.push_back(m);
        }
        any_tp |= tp > 1;
        p.stages.push_back(st);
        prev = sp.layer_end;
    }
    if (prev != g.n_layer) return "the stages end at layer " + std::to_string(prev) + " of " + std::to_string(g.n_layer);
    p.layout = p.stages.size() == 1 ? (any_tp ? GlmLayout::tp : GlmLayout::single)
                                    : (any_tp ? GlmLayout::tp_stages : GlmLayout::layer_split);
    if (o.cpu_rows > 0) {
        if (o.cpu_rows % o.ffn_align != 0 || o.cpu_rows >= g.ffn)
            return "the CPU slice's " + std::to_string(o.cpu_rows) + " FFN rows are not whole " +
                   std::to_string(o.ffn_align) + "-row blocks below " + std::to_string(g.ffn);
        if (any_tp) return "the CPU slice joins a one-card stage only (Q8's 16 GB cards)";
        p.cpu_j0 = g.ffn - o.cpu_rows;
        p.cpu_j1 = g.ffn;
        for (GlmMember& m : p.members) m.f_n = p.cpu_j0;   // the card keeps [0, j0)
    }
    if (o.drafter) p.drafter_member = p.stages.back().members.front();
    // the vision loan (Q9): on the first stage's first card when the model has several stages (TP2 x 2:
    // the stage without the drafter), else the drafter's / the only card's
    p.vision_member = p.stages.front().members.front();
    *out = std::move(p);
    return {};
}

// ---- the layout rows (exec::choose's candidates per host; G3 picks between them - Q6, Q8) ---------------

struct GlmLayoutRow {
    const char* id;
    const char* host;            // "mangonel", "mortar", "paul", "mac", "any"
    GlmLayout layout;
    int tp;                      // the TP width of a stage
    int cards;                   // the cards the row uses (from the front of the topology's card list)
    double cpu_share;            // the CPU slice's floor (fraction of the FFN rows)
    bool drafter;
    bool is_default;             // the host's default until G3 measures (D-011: the first rows become floors)
    const char* source;
};

inline const std::vector<GlmLayoutRow>& glm_layout_rows() {
    static const std::vector<GlmLayoutRow> kRows = {
        {"mangonel-tp2x2", "mangonel", GlmLayout::tp_stages, 2, 4, 0.0, true, true,
         "Q6: TP2 per socket pair x 2 stages - exec::choose's socket-pairs answer (no cross-socket all-reduce)"},
        {"mangonel-tp4", "mangonel", GlmLayout::tp, 4, 4, 0.0, true, false,
         "Q6: TP4 over all four T4s (GR11: the cross-socket all-reduce is the risk; G3 picks)"},
        {"mangonel-tp2-pair", "mangonel", GlmLayout::tp, 2, 2, 0.0, true, false,
         "Q6: one pair TP2, measured in the same G3 round (leaves the other pair to another model)"},
        {"mangonel-split4", "mangonel", GlmLayout::layer_split, 1, 4, 0.0, true, false,
         "reference: the plain layer split over four (exec's conservative default shape)"},
        {"mortar-a", "mortar", GlmLayout::single, 1, 1, 0.10, false, true,
         "Q8 (a): Q4_K, ~10 % of the FFN rows on the 9800X3D, <= 256K, no DFlash-2"},
        {"mortar-b", "mortar", GlmLayout::single, 1, 1, 0.25, true, false,
         "Q8 (b): DFlash-2 on, ~25 % of the FFN rows on the CPU (same G3 round; the faster is the default)"},
        {"paul-p40", "paul", GlmLayout::single, 1, 1, 0.0, true, true, "Q11: the P40 only, Q4_K + DFlash-2"},
        {"mac", "mac", GlmLayout::single, 1, 1, 0.0, true, true, "Q12: inside metal-unify, drafting narrow"},
        {"single", "any", GlmLayout::single, 1, 1, 0.0, true, true, "one card that holds the model"},
        {"single-cpu", "any", GlmLayout::single, 1, 1, 0.10, false, false, "a 16 GB card: as mortar (a)"},
    };
    return kRows;
}

inline const GlmLayoutRow* find_layout_row(const std::string& id) {
    for (const GlmLayoutRow& r : glm_layout_rows())
        if (id == r.id) return &r;
    return nullptr;
}

inline std::vector<const GlmLayoutRow*> layout_rows_for(const std::string& host) {
    std::vector<const GlmLayoutRow*> v;
    for (const GlmLayoutRow& r : glm_layout_rows())
        if (host == r.host) v.push_back(&r);
    return v;
}

// The host's default row (the "any" single-card row for an unknown host).
inline const GlmLayoutRow* default_layout_row(const std::string& host) {
    for (const GlmLayoutRow* r : layout_rows_for(host))
        if (r->is_default) return r;
    return find_layout_row("single");
}

namespace place_detail {

inline exec::ModelShape shape_of(const gl::Geometry& g) {
    exec::ModelShape s;
    s.n_layers = (int) g.n_layer;
    s.hidden = (uint64_t) g.embd;
    s.act_bytes = 4;   // the family's residual stream is F32 (the all-reduce's wire dtype)
    return s;
}

// The link a card set's collectives take: the slowest pair's kind (HostBounce if any pair lacks P2P).
inline CommKind group_link(const exec::TopologyFacts& t, const std::vector<int>& devs) {
    CommKind k = devs.size() > 1 ? CommKind::Peer : CommKind::None;
    for (size_t i = 0; i < devs.size(); ++i)
        for (size_t j = i + 1; j < devs.size(); ++j) {
            const CommKind pk = exec::pick_comm(t, devs[i], devs[j]);
            if (pk == CommKind::HostBounce) k = CommKind::HostBounce;
            else if (pk == CommKind::Nvlink && k == CommKind::Peer) k = CommKind::Nvlink;
        }
    return k;
}

}  // namespace place_detail

// The exec::Plan a layout row asks for on this topology (the cards from the front of the list; TP x stages
// groups the cards by socket, exec::choose's own grouping).  An empty plan (no stages) when the topology
// cannot carry the row (too few cards, a stage that would not be one socket).
inline exec::Plan row_plan(const GlmLayoutRow& row, const exec::TopologyFacts& topo, const gl::Geometry& g) {
    exec::Plan plan;
    plan.rule = row.id;
    const int n = (int) topo.devices.size();
    if (row.cards > n || row.cards < 1) {
        plan.notes.push_back(std::string(row.id) + ": needs " + std::to_string(row.cards) + " cards, the host has " +
                             std::to_string(n));
        return plan;
    }
    std::vector<int> devs;
    std::vector<uint64_t> vram;
    for (int i = 0; i < row.cards; ++i) {
        devs.push_back(topo.devices[(size_t) i].id);
        vram.push_back(topo.devices[(size_t) i].vram_bytes);
    }
    auto stage = [&](std::vector<int> d, int lb, int le, int tp) {
        exec::StagePlan s;
        s.devs = std::move(d);
        s.layer_begin = lb;
        s.layer_end = le;
        s.tp = tp;
        s.within = tp > 1 ? place_detail::group_link(topo, s.devs) : CommKind::None;
        plan.stages.push_back(s);
    };
    switch (row.layout) {
        case GlmLayout::single: stage({devs[0]}, 0, (int) g.n_layer, 1); break;
        case GlmLayout::tp: stage(devs, 0, (int) g.n_layer, row.tp); break;
        case GlmLayout::layer_split: {
            const std::vector<int> cuts = exec::detail::split_layers((int) g.n_layer, vram);
            int prev = 0;
            for (size_t i = 0; i < devs.size(); ++i) {
                const int le = i < cuts.size() ? cuts[i] : (int) g.n_layer;
                stage({devs[i]}, prev, le, 1);
                prev = le;
            }
            break;
        }
        case GlmLayout::tp_stages: {
            // exec::choose's socket-pairs grouping: the cards by NUMA node, a stage a node, tp = the group
            std::vector<std::vector<int>> groups;
            std::vector<long> keys;
            std::vector<uint64_t> w;
            for (int i = 0; i < row.cards; ++i) {
                const exec::DeviceFact& d = topo.devices[(size_t) i];
                const long key = d.numa_node;
                size_t k = 0;
                while (k < keys.size() && keys[k] != key) ++k;
                if (k == keys.size()) {
                    keys.push_back(key);
                    groups.push_back({});
                    w.push_back(0);
                }
                groups[k].push_back(d.id);
                w[k] += d.vram_bytes;
            }
            // unplaced cards (one NUMA key) fall back to consecutive groups of tp
            if (groups.size() == 1 && row.cards > row.tp) {
                groups.clear();
                w.clear();
                for (int i = 0; i < row.cards; i += row.tp) {
                    groups.push_back(std::vector<int>(devs.begin() + i, devs.begin() + std::min(row.cards, i + row.tp)));
                    w.push_back(1);
                }
            }
            for (const auto& gr : groups)
                if ((int) gr.size() != row.tp) {
                    plan.notes.push_back(std::string(row.id) + ": a stage would hold " + std::to_string(gr.size()) +
                                         " cards, not tp " + std::to_string(row.tp));
                    plan.stages.clear();
                    return plan;
                }
            const std::vector<int> cuts = exec::detail::split_layers((int) g.n_layer, w);
            int prev = 0;
            for (size_t i = 0; i < groups.size(); ++i) {
                const int le = i < cuts.size() ? cuts[i] : (int) g.n_layer;
                stage(groups[i], prev, le, row.tp);
                prev = le;
            }
            break;
        }
    }
    for (size_t i = 0; i + 1 < plan.stages.size(); ++i) {
        double gbs = 0;
        plan.stages[i].handoff =
            exec::detail::handoff_comm(topo, plan.stages[i].devs.back(), plan.stages[i + 1].devs.front(), &gbs);
    }
    return plan;
}

// exec::choose's own answer for the family's shape (the dense model: TP within the socket groups, stages
// across them) - what a host with no row of its own runs.
inline exec::Plan choose_plan(const exec::TopologyFacts& topo, const gl::Geometry& g, int tp_cap = 0) {
    exec::ChooseConfig cfg;
    cfg.allow_ep = false;
    cfg.tp_cap = tp_cap;
    return exec::choose(place_detail::shape_of(g), topo, cfg);
}

// ---- the per-card memory (the fit and the planner's must / guarantee per device) ----------------------

// The weight types by role (ggml block geometry; the GGUF's own per tensor - Q4_K_M mixes Q6_K rows in, so
// the model's bind measures the real bytes; this is the planner's estimate from the dominant type).
struct GlmTypes {
    gl::Quant qkvg, o, up, gate, down, head;
    static GlmTypes uniform(const std::string& t) {
        const gl::Quant q = gl::quant_for(t);
        return GlmTypes{q, q, q, q, q, q};
    }
};

struct GlmKvBytes {
    int64_t global_rec = 0;   // one (position, kv head, side) record of the global format
    int64_t ring_rec = 0;     // the same in the ring format
    int64_t ring_capacity = 0;
};

inline GlmKvBytes kv_bytes(const gl::Geometry& g, int64_t global_rec, int64_t ring_rec) {
    return GlmKvBytes{global_rec, ring_rec, ::glimmer::kernels::glm_ring_capacity(g.window)};
}

struct GlmDeviceNeed {
    int member = -1;
    int dev = 0;
    uint64_t weights = 0;        // the member's trunk share + its head rows (+ the drafter on its card)
    uint64_t comm = 0;           // the TP group's receive slots
    uint64_t per_cell = 0;       // kv_global per position on this card
    uint64_t fixed = 0;          // kv_local (+ drafter_kv) per conversation on this card
    int64_t n_global = 0, n_local = 0;
};

inline uint64_t rows_bytes(const gl::Quant& q, int64_t n_in, int64_t rows) { return q.bytes((uint64_t) (n_in * rows)); }

// The bytes of `cols` reduction columns of an (n_out, n_in) weight: n_out rows of cols elements.
inline uint64_t cols_bytes(const gl::Quant& q, int64_t cols, int64_t n_out) {
    return q.bytes((uint64_t) cols) * (uint64_t) n_out;
}

// The member's bytes.  drafter_bytes: the drafter's weights (+ its ring as `drafter_fixed`) on the drafter's
// card; a split head also puts a whole head beside the drafter (the drafter reads the target's full head).
inline GlmDeviceNeed device_need(const GlmPlacement& p, int mi, const gl::Geometry& g, const GlmTypes& t,
                                 const GlmKvBytes& kv, uint64_t drafter_bytes, uint64_t drafter_fixed,
                                 int64_t comm_slots) {
    const GlmMember& m = p.members[(size_t) mi];
    GlmDeviceNeed d;
    d.member = mi;
    d.dev = m.dev;
    const int64_t E = g.embd;
    uint64_t w = 0;
    for (int64_t il = m.layer_begin; il < m.layer_end; ++il) {
        w += (uint64_t) (4 * E + 2 * g.head_dim) * 4;                       // the six norms (F32)
        w += 2 * rows_bytes(t.qkvg, E, m.q_n);                              // q + gate
        w += 2 * rows_bytes(t.qkvg, E, m.kv_n * g.head_dim);                // k + v
        w += cols_bytes(t.o, m.q_n, E);                                     // o_proj's columns
        w += rows_bytes(t.up, E, m.f_n) + rows_bytes(t.gate, E, m.f_n);     // up + gate rows
        w += cols_bytes(t.down, m.f_n, E);                                  // down's columns
        if (g.is_swa[(size_t) il]) ++d.n_local;
        else ++d.n_global;
    }
    if (m.v_n > 0) w += rows_bytes(t.head, E, m.v_n) + (uint64_t) E * 4;   // the head rows + output_norm
    if (mi == p.drafter_member) {
        w += drafter_bytes;
        if (m.v_n < g.vocab) w += rows_bytes(t.head, E, g.vocab);           // the drafter's whole head
    }
    d.weights = w;
    if (m.tp > 1) d.comm = (uint64_t) 2 * (uint64_t) m.tp * (uint64_t) comm_slots * (uint64_t) E * 4;
    d.per_cell = (uint64_t) d.n_global * 2 * (uint64_t) m.kv_n * (uint64_t) kv.global_rec;
    d.fixed = (uint64_t) d.n_local * 2 * (uint64_t) kv.ring_capacity * (uint64_t) m.kv_n * (uint64_t) kv.ring_rec;
    if (mi == p.drafter_member) d.fixed += drafter_fixed;
    return d;
}

// ---- the stages' layers by time ----------------------------------------------------------------------------------
//
// Reads and steps run through the stages like through a pipeline, so the slowest stage sets the pace.  The kernels are
// bound by the cards' memory speed: a card's time a step goes with the weight bytes it reads - its layers, its head rows
// and, when writing, the drafter.  A read uses the layers alone.

// How much of the pace is writing's; the rest is reading's.  Measured on 2 + 2 T4s, 26 -> 35 of 52 layers first: long
// reads 21 % slower (both pairs work at once: the fuller one sets the pace), 4 chats writing +2 %, 8 chats ~ +12 %.
constexpr double kWriteShare = 0.25;

struct SplitScore {
    double pace = 0;    // the slowest stage's bytes, reading and writing weighed (less is faster)
    double room = 0;    // positions of conversation the tightest card holds, relative
};

inline SplitScore split_score(const GlmPlacement& p, const gl::Geometry& g, const GlmTypes& t, uint64_t drafter_bytes,
                              const std::vector<uint64_t>& vram, double write_share) {
    const GlmKvBytes kv = kv_bytes(g, 1, 1);
    double write = 0, read = 0, room = -1;
    for (int mi = 0; mi < p.n(); ++mi) {
        const GlmDeviceNeed d = device_need(p, mi, g, t, kv, drafter_bytes, 0, 0);
        GlmPlacement bare = p;
        bare.drafter_member = -1;
        bare.members[(size_t) mi].v_n = 0;
        write = std::max(write, (double) d.weights);
        read = std::max(read, (double) device_need(bare, mi, g, t, kv, 0, 0, 0).weights);
        const double left = (double) vram[(size_t) mi] - (double) d.weights;
        const double cells = d.per_cell > 0 ? left / (double) d.per_cell : left;
        room = room < 0 ? cells : std::min(room, cells);
    }
    return {write_share * write + (1.0 - write_share) * read, room};
}

// Takes layers off the last stage (it has the head and the drafter besides) while that makes the pace better and leaves
// the conversations as much room as `plan`, whose layers go by the cards' memory.  vram: by the placement's members;
// a card without a figure: the plan stays.
inline exec::Plan split_by_time(const gl::Geometry& g, const exec::Plan& plan, const GlmPlaceOpts& o, const GlmTypes& t,
                                uint64_t drafter_bytes, const std::vector<uint64_t>& vram, double write_share = kWriteShare) {
    GlmPlacement p;
    const size_t n = plan.stages.size();
    if (n < 2 || !o.drafter || !place(g, plan, o, &p).empty() || (int) vram.size() != p.n() ||
        std::count(vram.begin(), vram.end(), 0) > 0)
        return plan;
    const SplitScore first = split_score(p, g, t, drafter_bytes, vram, write_share);
    std::vector<uint64_t> weight;   // the other stages share by memory, as in `plan`
    for (size_t i = 0; i + 1 < n; ++i) weight.push_back((uint64_t) (plan.stages[i].layer_end - plan.stages[i].layer_begin));
    exec::Plan best = plan;
    double pace = first.pace;
    for (int last = plan.stages[n - 1].layer_end - plan.stages[n - 1].layer_begin - 1; last >= 1; --last) {
        exec::Plan c = plan;
        std::vector<int> cuts = exec::detail::split_layers((int) g.n_layer - last, weight);
        cuts.push_back((int) g.n_layer - last);
        for (size_t i = 0; i + 1 < n; ++i) c.stages[i].layer_end = c.stages[i + 1].layer_begin = cuts[i];
        if (!place(g, c, o, &p).empty()) continue;
        const SplitScore s = split_score(p, g, t, drafter_bytes, vram, write_share);
        if (s.room < first.room || s.pace >= pace) continue;   // (layers without global K/V make the room uneven)
        pace = s.pace;
        best = std::move(c);
    }
    return best;
}

// The bytes one FFN row moved to the CPU frees on the card, over every layer (gate + up rows, down column).
inline uint64_t ffn_row_bytes(const gl::Geometry& g, const GlmTypes& t, int64_t align) {
    const uint64_t blk = rows_bytes(t.up, g.embd, align) + rows_bytes(t.gate, g.embd, align) +
                         cols_bytes(t.down, align, g.embd);
    return blk * (uint64_t) g.n_layer / (uint64_t) align;
}

// The planner's CPU share (Q8): the least whole-block share that lets the card's `need` fit `capacity`,
// never below `floor_share` x ffn, at most ffn - align.  -1 when even the most the CPU can take does not fit.
inline int64_t plan_cpu_rows(const gl::Geometry& g, const GlmTypes& t, int64_t align, uint64_t need, uint64_t capacity,
                             double floor_share) {
    int64_t rows = (int64_t) (floor_share * (double) g.ffn + 0.5);
    rows = (rows + align - 1) / align * align;
    const uint64_t per = ffn_row_bytes(g, t, align);
    if (need > capacity && per > 0) {
        const uint64_t deficit = need - capacity;
        int64_t want = (int64_t) ((deficit + per - 1) / per);
        want = (want + align - 1) / align * align;
        rows = std::max(rows, want);
    }
    if (rows >= g.ffn) return -1;
    return rows;
}

// ---- the fit: per card and the host, at G conversations x ctx with a VRAM window per conversation -------

struct GlmFitLine {
    int dev = 0;
    uint64_t capacity = 0, must = 0, guarantee = 0, loan = 0;
    bool ok = false;
};

struct GlmFit {
    bool valid = false;
    int64_t g = 0, ctx = 0;
    int64_t window = 0;           // the VRAM window per conversation (cells; ctx = all in VRAM)
    uint64_t host_kv = 0;         // the host tier's guarantee: G x (ctx - window) x the per-cell bytes
    bool vision_counted = false;  // the loan fits beside the configured contexts (counted in the guarantee)
    int vision_dev = -1;
    std::vector<GlmFitLine> lines;
    std::string why;              // the largest term when invalid
};

struct GlmFitIn {
    std::vector<GlmDeviceNeed> need;         // per member (device_need)
    std::vector<uint64_t> capacity;          // per member: the card's capacity after the named overheads
    uint64_t scratch = 0;                    // the step scratch a card (the declaration's ScratchFn)
    uint64_t host_capacity = 0;              // pinned-capable host room for the host tier
    uint64_t vision_loan = 0;                // the activation loan during an encode (Q9; 0: no tower)
    int vision_member = -1;
    int64_t window_floor = 32768;            // the least VRAM window a conversation runs with (the start)
    int64_t window_align = 256;
};

// The largest VRAM window (<= ctx, in window_align steps) every card holds at G conversations; the rest of
// each conversation on the host tier.  Valid when the window reaches min(ctx, window_floor) and the host
// holds the rest.  The vision loan is counted only where it fits beside the configured contexts (R1: never
// cut context for pictures) - otherwise the encode parks K/V or runs on the CPU (vision_route).
inline GlmFit fit(const GlmFitIn& in, int64_t g_convs, int64_t ctx) {
    GlmFit f;
    f.g = g_convs;
    f.ctx = ctx;
    const size_t n = in.need.size();
    int64_t window = ctx;
    uint64_t host_per_cell = 0;
    for (size_t i = 0; i < n; ++i) {
        const GlmDeviceNeed& d = in.need[i];
        host_per_cell += d.per_cell;
        const uint64_t must = d.weights + d.comm + in.scratch;
        const uint64_t cap = i < in.capacity.size() ? in.capacity[i] : 0;
        const uint64_t fixed = (uint64_t) g_convs * d.fixed;
        if (must + fixed > cap) {
            window = -1;
            f.why = "device " + std::to_string(d.dev) + ": weights " + std::to_string(must) + " + rings " +
                    std::to_string(fixed) + " > " + std::to_string(cap);
            break;
        }
        if (d.per_cell > 0 && g_convs > 0) {
            const int64_t w = (int64_t) ((cap - must - fixed) / ((uint64_t) g_convs * d.per_cell));
            window = std::min(window, w);
        }
    }
    if (window >= 0) {
        if (window < ctx) window = window / in.window_align * in.window_align;
        const int64_t floor = std::min(ctx, in.window_floor);
        if (window < floor) {
            f.why = "the VRAM window " + std::to_string(window) + " is below " + std::to_string(floor);
            window = -1;
        }
    }
    f.window = std::max<int64_t>(window, 0);
    f.host_kv = window >= 0 ? (uint64_t) g_convs * (uint64_t) (ctx - window) * host_per_cell : 0;
    bool ok = window >= 0;
    if (ok && f.host_kv > in.host_capacity) {
        f.why = "host tier " + std::to_string(f.host_kv) + " > " + std::to_string(in.host_capacity);
        ok = false;
    }
    for (size_t i = 0; i < n; ++i) {
        const GlmDeviceNeed& d = in.need[i];
        GlmFitLine l;
        l.dev = d.dev;
        l.capacity = i < in.capacity.size() ? in.capacity[i] : 0;
        l.must = d.weights + d.comm + in.scratch;
        l.guarantee = (uint64_t) g_convs * (d.fixed + (uint64_t) f.window * d.per_cell);
        l.ok = l.must + l.guarantee <= l.capacity;
        f.lines.push_back(l);
    }
    f.valid = ok;
    if (ok && in.vision_loan > 0 && in.vision_member >= 0 && (size_t) in.vision_member < n) {
        GlmFitLine& l = f.lines[(size_t) in.vision_member];
        f.vision_dev = l.dev;
        if (l.must + l.guarantee + in.vision_loan <= l.capacity) {
            f.vision_counted = true;
            l.loan = in.vision_loan;
        }
    }
    return f;
}

// The largest G at ctx that fits (0: none); all_vram: every cell in VRAM (the plan's table counts), else
// the host tier takes what the VRAM window does not hold.
inline int64_t max_conversations(const GlmFitIn& in, int64_t ctx, bool all_vram = false, int64_t cap_g = 256) {
    int64_t best = 0;
    for (int64_t g = 1; g <= cap_g; ++g) {
        const GlmFit f = fit(in, g, ctx);
        if (!f.valid || (all_vram && f.window < ctx)) break;
        best = g;
    }
    return best;
}

// ---- the vision encode's route (Q9 + R1: no reservation; the order on a tight card) ----------------------

enum class VisionRoute { gpu, park_then_gpu, cpu };

struct VisionAsk {
    uint64_t loan = 0;                  // the activations at the picture's size (+ the stream buffer + context)
    uint64_t free_vram = 0;             // the loan card's free VRAM now
    std::vector<uint64_t> idle_kv;      // per idle conversation on that card: its VRAM K/V (parkable)
    uint64_t asking_kv = 0;             // the asking conversation's own VRAM K/V (it waits on the encode)
    uint64_t host_free = 0;             // host RAM free to hold the parked K/V
};

struct VisionPlan {
    VisionRoute route = VisionRoute::cpu;
    std::vector<int> park;              // the idle conversations to park (indices into idle_kv), in order
    bool park_asking = false;
    uint64_t parked = 0;                // the bytes moved to the host (counted in the host ledger)
};

// R1's order: (1) free VRAM now -> GPU; (2) else park idle conversations' K/V (largest first), then the
// asking one's, GPU, restore; (3) CPU only when the host cannot hold the parked K/V either.
inline VisionPlan vision_route(const VisionAsk& a) {
    VisionPlan p;
    if (a.loan <= a.free_vram) {
        p.route = VisionRoute::gpu;
        return p;
    }
    std::vector<int> order(a.idle_kv.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return a.idle_kv[(size_t) x] > a.idle_kv[(size_t) y]; });
    uint64_t free = a.free_vram, moved = 0;
    for (int i : order) {
        if (free >= a.loan) break;
        if (moved + a.idle_kv[(size_t) i] > a.host_free) continue;
        p.park.push_back(i);
        free += a.idle_kv[(size_t) i];
        moved += a.idle_kv[(size_t) i];
    }
    if (free < a.loan && moved + a.asking_kv <= a.host_free) {
        p.park_asking = true;
        free += a.asking_kv;
        moved += a.asking_kv;
    }
    if (free >= a.loan) {
        p.route = VisionRoute::park_then_gpu;
        p.parked = moved;
        return p;
    }
    return VisionPlan{};   // the CPU encode: nothing parked
}

// The loan's planning figure (PLAN-glimmer section 6, ESTIMATE until GL1.5 measures vision-memory.json):
// the activations at 4,096 tokens (~1.5 GiB) + the layer-streaming buffer (~0.2) + the vision process's
// context (~0.3) on CUDA / HIP.  Not in it: the tower's weights, which vision-glimmer keeps on the card while it runs
// (GlimmerTower::place asks for both; the program ends soon after the encode).  Only during an encode; nothing is reserved at load (Q9).
inline constexpr uint64_t kVisionLoanEstimate = (uint64_t) (1.8 * 1024 * 1024 * 1024);

}  // namespace saguaro::model::glimmer
