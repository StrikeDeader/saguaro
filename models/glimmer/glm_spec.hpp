// models/glimmer/glm_spec.hpp - the Muse Glimmer family's declaration (ref/ARCH-saguaro.md 3;
// PLAN-glimmer GL1.1): the bridge from the family's OWN declaration - GL0.2's glimmer::loader::ModelSpec,
// which already carries PLAN-glimmer section 3 / section 7's numbers (the per-layer and head bytes, the
// K/V figures in the three formats, the drafter's geometry and state, the caps) - onto the RUNTIME's
// ModelSpec, the seat at include/saguaro/model/model.hpp (ARCH 3: "A model DECLARES everything; the
// runtime plans, allocates, schedules and saves").
//
// Pure: no GPU, no engine, no allocation (ARCH 3's "describe() is pure - from the artifact + the host
// facts"). describe() is total (the DS4 seat's pattern): a pack that will not declare lands the empty
// spec - the family's identity with zeros - and bind() names the error.
//
// The state parts follow the plan's table (section 3) and DRAFT-3 (the drafter's parts ride with the
// conversation).  The runtime allocates them and hands them back to every call as SeqView::kv, in this
// order (kPart*); the layouts inside a region are below (part_layout), so the runtime moves bytes and the
// model computes every pointer from the view:
//   kv_global  per cell: the global (NoPE) layers' K/V - [global layer g][side K, V][cell][n_kv][record]
//              per region (host [0, split), vram after), the record in the global format (kv_formats)
//   kv_local   fixed: the local (SWA) layers' rings - [local layer l][side][slot < window + 16][n_kv]
//              [record], the record in the ring format; 82 MB at 30B in FP16
//   drafter_kv fixed: the DFlash-2 drafter's ring (glimmer::kernels::Dflash2::ring_bytes(): the library's
//              f32 form, [layer][side][kv head][slot < window + block][head_dim]); with a drafter only
// The drafter's taps are NOT a part: the model hands every position's taps to the drafter inside the call
// that computed them (the drafter's ring reads positions below the block, so a rejected cell's taps are
// overwritten before they are read), so they live in the step's scratch.
// The formats follow the activation path (kv_formats): an F32 pack (the tiny goldens' pure-math path)
// stores F32 rings and F32 global K/V; a quantised pack the production formats - the FP16 rings and the
// trained INT4-g32 global K/V (Q3's default; INT8 is the config setting GL1.3 exposes).
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include "glm_place.hpp"

#include "glimmer/kernels/glm_kv_fmt.hpp"
#include "glimmer/kernels/glm_store.hpp"
#include "glimmer/loader/gguf_loader.hpp"
#include "saguaro/kernels/glimmer_attn.hpp"
#include "saguaro/kernels/glimmer_linear.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace saguaro::model::glimmer {

// The family's loader + kernels namespaces (the aliases keep the references inside this namespace
// unambiguous - a bare `glimmer::` here would resolve to saguaro::model::glimmer itself).
namespace gl = ::glimmer::loader;
namespace gk = ::glimmer::kernels;

using saguaro::model::Caps;
using saguaro::model::DraftKind;
using saguaro::model::DeterminismClass;
using saguaro::model::LayerRange;
using saguaro::model::ModelSpec;
using saguaro::model::NumaAffinity;
using saguaro::model::ParallelMode;
using saguaro::model::StatePart;
using saguaro::model::StepShape;
using saguaro::model::Tier;
using saguaro::model::VisionSpec;
using saguaro::model::WeightGroup;

// ---- the answer_reserve (D-001: compiled per family; the table's row is the source, never a setting) -------

inline int64_t answer_reserve_cells(std::string_view family) {
    for (const config::FamilyAnswerReserve& row : config::kAnswerReserve)
        if (family == row.family) return row.cells;
    return 32768;   // the table carries no glimmer row yet (GL0.9's tuning pass adds it); the fallback is
                    // the plan's compiled value (PLAN-glimmer section 7: answer_reserve 32,768)
}

// ---- the empty declaration (the total describe()'s refusal shape: the identity, zeros) ----------------------

inline ModelSpec empty_spec() {
    ModelSpec s;
    s.info.family = "glimmer";
    s.info.architecture = "muse-glimmer";
    return s;
}

// ---- the state parts' order and layouts (the model and the declaration share these) ----------------------

inline constexpr int kPartGlobal = 0;    // kv_global
inline constexpr int kPartLocal = 1;     // kv_local
inline constexpr int kPartDrafter = 2;   // drafter_kv (with a drafter only)

// The K/V formats a pack runs: the f32 path's F32 for an F32 pack, else the FP16 ring and the trained
// INT4-g32 global store (Q3).  The q projection's type decides, as the activation path does.
struct KvFormats {
    int ring = maya::kernels::kGlmKvF32;
    int global = maya::kernels::kGlmKvF32;
};

inline bool f32_path(const gl::Pack& p) {
    const auto it = p.model.tensor_types.find("blk.0.attn_q.weight");
    return it != p.model.tensor_types.end() && it->second == "F32";
}

// A format setting over the path's default (-1: the default). Q3: the global K/V's INT8 is a config
// setting; F16 / F32 serve parity runs against llama.cpp's FP16 K/V (the real slice's goldens).
struct KvOverride {
    int ring = -1;
    int global = -1;
};

inline KvFormats kv_formats(const gl::Pack& p, const KvOverride& o = {}) {
    KvFormats f;
    if (!f32_path(p)) {
        f.ring = maya::kernels::kGlmKvF16;
        f.global = gk::kGlmKvInt4G32;
    }
    if (o.ring >= 0) f.ring = o.ring;
    if (o.global >= 0) f.global = o.global;
    return f;
}

// One record (one position, one kv head, one side) in a format.
inline int64_t kv_record_bytes(int fmt, int64_t head_dim) {
    return fmt == gk::kGlmKvInt4G32 ? gk::glm_int4_record_bytes(head_dim)
                                    : maya::kernels::glm_kv_record_bytes((maya::kernels::GlmKvFmt) fmt, head_dim);
}

// kv_global: the bytes of one (global layer, side) block of a region holding `cells` positions, and the
// bytes a cell costs over every global layer and side (the part's bytes_per_cell).
inline int64_t global_block_bytes(const gl::Geometry& g, int fmt, int64_t cells) {
    return cells * g.n_kv * kv_record_bytes(fmt, g.head_dim);
}
inline int64_t global_bytes_per_cell(const gl::Geometry& g, int fmt) {
    return g.n_global() * 2 * global_block_bytes(g, fmt, 1);
}

// kv_local: one (local layer, side) ring and the part's fixed bytes.
inline int64_t ring_block_bytes(const gl::Geometry& g, int fmt) {
    return gk::glm_ring_capacity(g.window) * g.n_kv * kv_record_bytes(fmt, g.head_dim);
}
inline int64_t local_fixed_bytes(const gl::Geometry& g, int fmt) { return g.n_local() * 2 * ring_block_bytes(g, fmt); }

// drafter_kv: the DFlash-2 library's ring (Dflash2::ring_bytes()'s arithmetic, from the loader's geometry).
inline int64_t drafter_ring_bytes(const gl::DFlashGeometry& d) {
    return d.n_layer * 2 * d.n_kv * (d.window + d.block_size) * d.head_dim * (int64_t) sizeof(float);
}

// ---- the per-slot scratch estimate (ARCH 3's ScratchFn: bytes for a StepShape per device) -------------------

// The places a lone card's host-held FFN matrices pass through on the card (glm_model.cpp's HostRing).
inline constexpr int kHostSlots = 2;

// One slot's forward workspace (a decode cell or a read position): the buffers glm_model.cpp's
// Impl::grow() sizes per slot - the f32 activations (x, x2, cur, y, res, pre, down: 7 x E; q, gate,
// attn_out, gated, qn: 5 x qdim; kn, k, v: 3 x kdim; up, gt, act: 3 x FF), the split-K partials at the
// policy's cap, the drafter's taps (n_taps x E), the q8_1 forms on the quantised path (xq, preq, hq: E;
// gatedq: qdim; actq: FF), the host staging (the embedding rows, the views, the append plans, the store
// descriptors, the position, the row pointer) - except the stage hand-off's B_HAND payload (2 x E floats,
// multi-stage placements only; placement carves the scratch exactly, so the estimate's miss is inert).
// The model's own workspace until the planner hands it the step's ScratchView (GL1.2); a read uses 16
// slots (its sub-batch).
inline uint64_t per_slot_bytes(const gl::Geometry& g, int64_t n_taps, bool quant) {
    const int64_t E = g.embd, FF = g.ffn;
    const int64_t qdim = g.n_head * g.head_dim, kdim = g.n_kv * g.head_dim;
    const int64_t gqa = g.n_kv > 0 ? g.n_head / g.n_kv : 0;
    uint64_t bytes = (uint64_t) (7 * E + 5 * qdim + 3 * kdim + 3 * FF + n_taps * E + E) * 4;
    bytes += (uint64_t) maya::kernels::glimmer_attn_partials_elems(1, g.n_kv, maya::kernels::kGlmMaxSplits, gqa,
                                                                   g.head_dim) *
             4;
    if (quant)
        bytes += (uint64_t) maya::kernels::q8_1_row_bytes(E) * 3 + (uint64_t) maya::kernels::q8_1_row_bytes(qdim) +
                 (uint64_t) maya::kernels::q8_1_row_bytes(FF);
    bytes += (uint64_t) g.n_kv * sizeof(maya::kernels::GlmKvView) * 2 + 2 * sizeof(gk::GlmAppendPlan) +
             sizeof(gk::GlmRingStore) + sizeof(gk::GlmGlobalStore) + sizeof(int64_t) + sizeof(void*);
    return bytes;
}

// ---- describe() (ARCH 3: pure - from the pack, no allocation) ------------------------------------------------

inline ModelSpec describe(const gl::Pack& p, const KvOverride& kv_override = {}) {
    try {
        const gl::Geometry& g = p.geo;
        const gl::Quant uniform = gl::quant_for(p.model.dominant);
        gl::Quant d_uniform;
        const gl::DFlashGeometry* d = nullptr;
        const std::map<std::string, std::string>* d_types = nullptr;
        if (p.has_drafter) {
            d_uniform = gl::quant_for(p.drafter.dominant);
            d = &p.dgeo;
            d_types = &p.drafter.tensor_types;
        }
        // the loader's own declaration (GL0.2): every byte figure, the K/V arithmetic and the drafter's
        // geometry - the numbers the golden tests and glimmer_loader_test hold.
        const gl::ModelSpec ls =
            gl::describe(g, uniform, &p.model.tensor_types, d, d_uniform, d_types);

        ModelSpec s;
        s.info.family = "glimmer";
        s.info.architecture = "muse-glimmer";
        s.info.name = ls.name;
        s.info.trained_context = ls.context;
        s.info.vocab = ls.vocab;
        s.info.layers = ls.layers;

        // the caps (PLAN-glimmer section 7): a read runs beside decode, a read in parts keeps its room,
        // a run of chunks pauses at a layer boundary; the pictures and video ride the external tower
        // (GL1.5 streams it, Q9 - the mmproj's presence in the pack is the family's vision fact); the
        // global K/V has a host tier (GL1.3 fills it); the parallel shapes are the plan's {tp,
        // layer_split, cpu_slice} (the seat's cpu_lane is the cpu_slice's seat name); the drafter is
        // DFlash-2 (the kind is dflash, ARCH 3's DraftKind) when the pack carries one; turbo is empty
        // (Q14: no Turbo until a lossy mode is proposed).
        Caps& c = s.caps;
        c.read_beside = true;
        c.keep_read = true;
        c.layer_pause = true;
        c.images = p.mmproj.present;
        c.kv_host_tier = true;
        c.parallel = {ParallelMode::tp, ParallelMode::layer_split, ParallelMode::cpu_lane};
        if (ls.has_drafter) c.drafts = {DraftKind::dflash};
        c.turbo = {};

        // the weights that must stay (PLAN-glimmer section 7's must: 52 layers x 272.3 MB + head 756 MB;
        // the embedding stays in host RAM, dequantised per token - not a must).  The trunk is the per-layer
        // group; the head is ONE vocab-split tensor, not a per-layer weight, so its group carries the empty
        // range (it claims no layer) with the whole head's bytes - the planner sums the bytes either way.
        {
            WeightGroup trunk;
            trunk.name = "trunk";
            trunk.bytes = (uint64_t) std::max<int64_t>(0, ls.per_layer);
            trunk.quant = p.model.dominant;
            trunk.layers = LayerRange{0, (int) ls.layers};
            s.must.push_back(trunk);
            WeightGroup head;
            head.name = "head";
            head.bytes = (uint64_t) std::max<int64_t>(0, ls.head_bytes);
            head.quant = p.model.dominant;
            head.layers = LayerRange{0, 0};
            s.must.push_back(head);
        }
        // no experts: a dense family (PLAN-glimmer section 7: "experts is empty, so the give-way table
        // has nothing at the expert steps").

        // the conversation's state (PLAN-glimmer section 3's table; DRAFT-3: the drafter's part with it), in
        // the kPart* order, sized from the layouts above in the pack's formats
        {
            const KvFormats f = kv_formats(p, kv_override);
            StatePart kv;
            kv.name = "kv_global";
            kv.tiers = Tier::both;   // vram, then the host tier (GL1.3)
            kv.bytes_per_cell = (uint64_t) global_bytes_per_cell(g, f.global);
            kv.fixed_bytes = 0;
            kv.blocks = std::max<int>(1, 2 * (int) g.n_global());   // block-major: one run a (global layer, side)
            kv.layers = LayerRange{0, (int) ls.layers};
            kv.numa = NumaAffinity{};   // -1: the runtime places it on the node of its device (CTX-3a)
            s.state.push_back(kv);
            StatePart kl;
            kl.name = "kv_local";
            kl.tiers = Tier::vram;      // the fixed rings (window + 16 a layer)
            kl.bytes_per_cell = 0;
            kl.fixed_bytes = (uint64_t) local_fixed_bytes(g, f.ring);
            kl.layers = LayerRange{0, (int) ls.layers};
            s.state.push_back(kl);
            s.rewind = 16;   // the rings' slots past the window, the drafter's too
            if (ls.has_drafter) {
                StatePart dkv;
                dkv.name = "drafter_kv";
                dkv.tiers = Tier::vram;
                dkv.bytes_per_cell = 0;
                dkv.fixed_bytes = (uint64_t) drafter_ring_bytes(p.dgeo);
                dkv.layers = LayerRange{0, (int) ls.layers};
                s.state.push_back(dkv);
            }
        }

        // the scratch (ARCH 3's ScratchFn): the per-slot figure times the shape's slots - the model scales
        // its workspace with rows (the width is the bound; a verify window walks it in lockstep calls).
        const uint64_t per_slot =
            per_slot_bytes(g, ls.has_drafter ? (int64_t) p.dgeo.target_layers.size() : 0, !f32_path(p));
        s.scratch = [per_slot](const StepShape& shape) {
            const uint64_t slots = (uint64_t) std::max(1, shape.rows) * (uint64_t) std::max(1, shape.width);
            return std::max<uint64_t>(slots, 16) * per_slot;   // a read's sub-batch is 16 slots
        };

        // the vision tower (GL1.5 sizes the peak; Q9: only the activations are a loan, counted during an
        // encode - no reservation).  The tower's max input is 4,096 tokens a picture (the plan's limit).
        if (p.mmproj.present) {
            VisionSpec v;
            // the activation loan, counted in the planner's guarantee (D-031) - not reserved: free for K/V
            // growth between encodes.  glm_place.hpp's ESTIMATE until GL1.5 measures vision-memory.json.
            v.peak_bytes = kVisionLoanEstimate;
            v.tokens_per_picture = 4096;
            v.served = true;    // GlimmerTower reads them, on the card when it has the room
            v.on_card = true;
            s.vision = v;
        }

        s.det = DeterminismClass::E1;   // PLAN-glimmer section 7: E1 (MMQ rounding order; the G2 bar, not
                                        // greedy identity - PolyStrata #897)
        s.answer_reserve = answer_reserve_cells("glimmer");
        return s;
    } catch (...) {
        // describe() is total: a pack that will not declare lands the empty spec; bind() names the error.
        return empty_spec();
    }
}

// ---- the declaration under a placement (GL1.2): the state parts per member (glm_place.hpp's order) ---------

// One member's kv_global bytes per cell and kv_local fixed bytes (its global / local layers x its K/V heads).
inline int64_t member_global_bpc(const gl::Geometry& g, const GlmMember& m, int fmt) {
    int64_t ng = 0;
    for (int64_t il = m.layer_begin; il < m.layer_end; ++il) ng += g.is_swa[(size_t) il] ? 0 : 1;
    return ng * 2 * m.kv_n * kv_record_bytes(fmt, g.head_dim);
}
inline int64_t member_local_fixed(const gl::Geometry& g, const GlmMember& m, int fmt) {
    int64_t nl = 0;
    for (int64_t il = m.layer_begin; il < m.layer_end; ++il) nl += g.is_swa[(size_t) il] ? 1 : 0;
    return nl * 2 * gk::glm_ring_capacity(g.window) * m.kv_n * kv_record_bytes(fmt, g.head_dim);
}

// describe() with the parts laid out per member: [kv_global m, kv_local m] for every member, then drafter_kv
// (the drafter's card).  One member is describe()'s own declaration, byte for byte.  The must weights stay
// the model's totals (the per-card split is glm_place.hpp's device_need); the scratch is the caller's (the
// bound model declares its own, glm_model.cpp).
inline ModelSpec describe_placed(const gl::Pack& p, const GlmPlacement& pl, const KvOverride& kv_override = {},
                                 bool drafter = true) {
    ModelSpec s = describe(p, kv_override);
    if (s.state.empty()) return s;
    const bool with_drafter = drafter && p.has_drafter && s.state.size() > (size_t) kPartDrafter;
    if (!with_drafter) {
        s.caps.drafts.clear();
        s.state.resize((size_t) kPartDrafter);
    }
    if (pl.n() == 1) return s;
    const KvFormats f = kv_formats(p, kv_override);
    std::vector<StatePart> st;
    for (int mi = 0; mi < pl.n(); ++mi) {
        const GlmMember& m = pl.members[(size_t) mi];
        StatePart kv = s.state[(size_t) kPartGlobal];
        kv.name = "kv_global@" + std::to_string(mi);
        kv.bytes_per_cell = (uint64_t) member_global_bpc(p.geo, m, f.global);
        int ng = 0;
        for (int64_t il = m.layer_begin; il < m.layer_end; ++il) ng += p.geo.is_swa[(size_t) il] ? 0 : 1;
        kv.blocks = std::max(1, 2 * ng);
        kv.layers = LayerRange{(int) m.layer_begin, (int) m.layer_end};
        st.push_back(kv);
        StatePart kl = s.state[(size_t) kPartLocal];
        kl.name = "kv_local@" + std::to_string(mi);
        kl.fixed_bytes = (uint64_t) member_local_fixed(p.geo, m, f.ring);
        kl.layers = kv.layers;
        st.push_back(kl);
    }
    if (with_drafter) st.push_back(s.state[(size_t) kPartDrafter]);
    s.state = std::move(st);
    return s;
}

// ---- the host's route (ModelConfig: the device set, its facts, the layout) ------------------------------------

// The config's cards with the host's facts, in the config's order (a card the facts do not name: no NUMA node, no
// VRAM figure).
inline exec::TopologyFacts config_topology(const ModelConfig& cfg) {
    exec::TopologyFacts t;
    t.links = cfg.topology.links;
    const std::vector<int> devs = cfg.devices.empty() ? std::vector<int>{0} : cfg.devices;
    for (int d : devs) {
        exec::DeviceFact f{d, "", 0, -1, 0, 0};
        for (const exec::DeviceFact& x : cfg.topology.devices)
            if (x.id == d) f = x;
        t.devices.push_back(f);
    }
    return t;
}

// The FFN cut's alignment for the pack (the down projection's block, glm_place.hpp's ffn_align).
inline int64_t pack_ffn_align(const gl::Pack& p) {
    int be = 0, bb = 0;
    maya::block_geometry(p.model.tensors.at("blk.0.ffn_down.weight")->type, be, bb);
    return ffn_align(be);
}

// describe() and bind() place with this one function, so the parts' cards describe() reports are the ones bind()
// binds.  One device: the one-card plan.  Several: cfg.layout "exec" (the default: exec::choose's answer for the
// dense family - TP inside the socket groups, stages across them), "layer-split" (a stage a card, the listed
// order, layers by VRAM), "single" (the first card), or a layout row of glm_layout_rows() (mangonel-tp2x2, ...).
// The CPU slice's rows (a row with a cpu_share) need the planner's share and are refused here by name.
inline std::string place_config(const ModelConfig& cfg, const gl::Pack& pack, bool drafter, GlmPlacement* out) {
    const gl::Geometry& g = pack.geo;
    const exec::TopologyFacts topo = config_topology(cfg);
    const std::string lay = cfg.layout.empty() ? (topo.devices.size() > 1 ? "exec" : "single") : cfg.layout;
    exec::Plan plan;
    GlmPlaceOpts o;
    o.ffn_align = pack_ffn_align(pack);
    o.drafter = drafter;
    auto one = [&](int d) {
        exec::StagePlan st;
        st.devs = {d};
        st.layer_end = (int) g.n_layer;
        plan.stages.push_back(st);
        plan.rule = "one-card";
    };
    if (lay == "single" || topo.devices.size() == 1) {
        one(topo.devices[0].id);
    } else if (lay == "exec") {
        plan = choose_plan(topo, g);
    } else if (lay == "layer-split") {
        GlmLayoutRow row{"layer-split", "any", GlmLayout::layer_split, 1, (int) topo.devices.size(), 0.0, true, false, ""};
        plan = row_plan(row, topo, g);
    } else if (const GlmLayoutRow* row = find_layout_row(lay)) {
        if (row->cpu_share > 0)
            return "layout " + lay + " takes a CPU slice (its share is the planner's plan_cpu_rows, not wired to the host)";
        plan = row_plan(*row, topo, g);
        o.row = row->id;
    } else {
        return "no Glimmer layout '" + lay + "' (single, layer-split, exec, or a row of glm_layout_rows)";
    }
    if (plan.stages.size() > 1 && drafter && pack.has_drafter) {
        const gl::Quant q = gl::quant_for(pack.model.dominant);
        const gl::ModelSpec ls = gl::describe(g, q, &pack.model.tensor_types, &pack.dgeo, gl::quant_for(pack.drafter.dominant),
                                              &pack.drafter.tensor_types);
        std::vector<uint64_t> vram;   // (place() keeps the stages' card order)
        for (const exec::StagePlan& st : plan.stages)
            for (const int dev : st.devs)
                for (const exec::DeviceFact& f : topo.devices)
                    if (f.id == dev) vram.push_back(f.vram_bytes);
        plan = split_by_time(g, plan, o, GlmTypes{q, q, q, q, q, q}, (uint64_t) std::max<int64_t>(0, ls.drafter_total), vram);
    }
    if (plan.stages.empty())
        return "layout " + lay + " has no plan on these cards" + (plan.notes.empty() ? "" : ": " + plan.notes.front());
    const std::string why = place(g, plan, o, out);
    if (why.empty() && out->n() == 1 && !out->cpu_slice())
        out->host_ffn = std::clamp<int64_t>(cfg.host_units, 0, 3 * g.n_layer);
    return why;
}

// The layout in one line, as NemoChonk's (the speed matrix reads it: tools/card_tests/rc2_window/steps.py
// parse_layout_line): the cards sharing each stage's matrices, its layers, the head's card, the drafter's.
inline std::string layout_line(const GlmPlacement& pl) {
    std::string lay = std::string("layout: name=") + layout_name(pl.layout) + " (" + pl.row + ") stages=";
    for (size_t si = 0; si < pl.stages.size(); ++si) {
        const GlmStage& st = pl.stages[si];
        if (si) lay += ";";
        lay += std::to_string(si) + ":[";
        for (size_t k = 0; k < st.members.size(); ++k) {
            if (k) lay += ",";
            lay += std::to_string(pl.members[(size_t) st.members[k]].dev);
        }
        lay += "]b" + std::to_string(st.layer_begin) + "-" + std::to_string(st.layer_end);
        if (st.tp > 1) lay += "tp" + std::to_string(st.tp);
    }
    lay += " head=" + std::to_string(pl.members[(size_t) pl.stages.back().members.front()].dev);
    return lay + (pl.drafter_member >= 0
                      ? " drafter=" + std::to_string(pl.members[(size_t) pl.drafter_member].dev) : " drafter=none");
}

// The bytes of the FFN matrices a placement keeps in host memory (glm_place.hpp's host_ffn_at).
inline uint64_t host_ffn_bytes(const gl::Pack& p, const GlmPlacement& pl) {
    uint64_t b = 0;
    const char* const names[] = {"ffn_up.weight", "ffn_gate.weight", "ffn_down.weight"};
    for (int64_t il = 0; pl.host_ffn > 0 && il < p.geo.n_layer; ++il)
        for (int k = 0; k < 3; ++k)
            if (host_ffn_at(pl.host_ffn, p.geo.n_layer, il, k)) {
                const auto it = p.model.tensors.find("blk." + std::to_string(il) + "." + names[k]);
                int be = 0, bb = 0;
                if (it == p.model.tensors.end()) continue;
                maya::block_geometry(it->second->type, be, bb);
                if (be > 0) b += (uint64_t) it->second->elements() / (uint64_t) be * (uint64_t) bb;
            }
    return b;
}

// What bind() puts on one member's card, and the host memory it pins for it.
struct GlmMemberBytes {
    uint64_t weights = 0, work = 0;   // as asked for
    uint64_t slack = 0;               // the allocator's rounding and the kernels' code
    uint64_t late = 0;                // the kernels' scratch, allocated by the first calls
    uint64_t read = 0;                // of these, the wide read's
    uint64_t host = 0;
};
// Per member, from the sizes bind() allocates by (glm_model.cpp).
std::vector<GlmMemberBytes> bind_bytes(const ModelConfig& cfg, gl::Pack pack, const GlmPlacement& pl, int* window_rows = nullptr);

// An FFN matrix's bytes where a placement can keep some in host memory (one card, no CPU slice), else 0.
inline uint64_t host_unit(const gl::Pack& p, GlmPlacement pl) {
    if (pl.n() != 1 || pl.cpu_slice()) return 0;
    pl.host_ffn = 3 * p.geo.n_layer;
    return host_ffn_bytes(p, pl) / (uint64_t) pl.host_ffn;
}

// The placement as the runtime's report (model.hpp's Placement).
inline Placement placement_report(const GlmPlacement& pl, const std::vector<GlmMemberBytes>& bytes, uint64_t unit, int window_rows = 0) {
    Placement r;
    r.layout = std::string(layout_name(pl.layout)) + " (" + pl.row + ")";
    for (int mi = 0; mi < pl.n(); ++mi) {
        const GlmMember& m = pl.members[(size_t) mi];
        const GlmMemberBytes& b = bytes[(size_t) mi];
        DevicePlace dp;
        dp.dev = m.dev;
        dp.layers = LayerRange{(int) m.layer_begin, (int) m.layer_end};
        dp.role = "stage " + std::to_string(m.stage) + " layers " + std::to_string(m.layer_begin) + "-" +
                  std::to_string(m.layer_end) + (m.tp > 1 ? " tp " + std::to_string(m.rank) + "/" + std::to_string(m.tp) : "") +
                  (m.v_n > 0 ? " + head" : "") + (mi == pl.drafter_member ? " + drafter" : "");
        dp.weight_bytes = b.weights;
        dp.work_bytes = b.work;
        dp.slack_bytes = b.slack;
        dp.scratch_bytes = b.late;
        dp.read_bytes = b.read;
        dp.host_bytes = b.host;
        r.devices.push_back(dp);
    }
    r.window_rows = window_rows;
    r.logits_dev = pl.members[(size_t) pl.stages.back().members.front()].dev;
    r.notes.push_back(layout_line(pl));
    if (unit > 0) {
        r.host_unit_bytes = unit;
        r.host_units_max = 3 * pl.stages.back().layer_end;
        r.host_units = pl.host_ffn;
        r.host_unit_slot = held_slot_bytes(unit);
        if (pl.host_ffn > 0)
            r.notes.push_back(std::to_string(pl.host_ffn) + " of " + std::to_string(r.host_units_max) +
                              " FFN matrices are read from host memory: the card does not hold them all");
    }
    return r;
}

// The parts' cards under a placement (describe_placed's order: [kv_global m, kv_local m] a member, drafter_kv on the
// drafter's card; one member: glm_spec.hpp's kPart* on its card).
inline void place_parts(ModelSpec& s, const GlmPlacement& pl) {
    for (size_t i = 0; i < s.state.size(); ++i) {
        const int mi = pl.n() == 1 ? 0 : (int) i < 2 * pl.n() ? (int) i / 2 : std::max(0, pl.drafter_member);
        s.state[i].dev = s.state[i].tiers == Tier::host ? -1 : pl.members[(size_t) mi].dev;
    }
}

}  // namespace saguaro::model::glimmer
