// models/nemochonk/model/nc_spec.hpp - the NemoChonk family's declaration (ref/ARCH-saguaro.md 3; PLAN-nemochonk
// section 7's ModelSpec): N0.2's loader ModelSpec (the section 3 / 6 numbers loader_test already holds) bridged
// onto the runtime's ModelSpec seat (include/saguaro/model/model.hpp).
//
// Pure: the pack's header and tensor directory only, no GPU, no allocation.  describe() is total - a pack that
// will not declare lands the empty spec (the family's identity, zeros) and bind() names the error.
//
//   caps    read_beside, keep_read, layer_pause; images when cfg.mmproj names a readable mmproj (the seat's
//           loan and tokens-per-picture rule; host-pictures-141 step 2 - the card path is N1.6's follow-up);
//           kv_host_tier (Q7: the
//           main K/V rows past a VRAM window stream from host RAM, N1.4); parallel {layer_split, cpu_lane}
//           (tp later, P9); drafts {mtp} when the pack carries the MTP block; turbo {} (Q13)
//   must    the trunk's dense weights (one group over the trunk's layers), the MTP block's dense weights, the
//           head (one tensor, the empty range); the embedding stays in host RAM (section 4) - not a must
//   experts 28 + 1 groups of 512 x bytes-an-expert (MXFP4 3.342 MB; the file's own type)
//   state   nc_state.hpp's parts, one per block: kv.<b> (both tiers, 528 B a cell), index_keys.<b> (128 B) +
//           index_scales.<b> (4 B) in VRAM, gdp.<b> (fixed, both tiers) + gdp_window.<b> (the verify window,
//           VRAM, when steps can be wider than one token), mtp_h (the drafter's h rows), nc_meta (host, 64 B)
//   det     E1; answer_reserve 32768 (the table's family row, else the plan's compiled value)
#pragma once

#include "nemochonk/kernels/gdp_chunk.hpp"
#include "nemochonk/loader/gguf_loader.hpp"
#include "nemochonk/model/nc_model.hpp"   // NcOptions (the factory's planned shape), part_devices()
#include "nemochonk/model/nc_place.hpp"
#include "nemochonk/model/nc_scratch.hpp"
#include "nemochonk/model/nc_state.hpp"
#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/experts/host_mem.hpp"
#include "saguaro/model/model.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace nemochonk::model {

// The kernels' scratch a stage's card reserves at bind (NcModel::reserve_kernel_scratch), booked from the geometry:
// every dense product's widest input / output, the MoE inputs and picks, the GDP scan's workspace, the MQA workspace
// - an upper bound of the shape bind measures from the bound matrices (ops::nc_kernel_scratch_bytes sizes both).
inline size_t stage_kernel_scratch(const NcPlacement& p, const NcCosts& c, const loader::Geometry& g, int s,
                                   size_t max_T) {
    ops::KernelScratchShape k;
    k.rows = (int64_t) max_T;
    k.native = c.native_rows;
    const int64_t shexp = g.expert_hidden * std::max<int64_t>(1, g.n_shared);
    for (int64_t w : {g.dim, g.n_heads * g.head_dim, g.gdp_v_heads * g.gdp_v_dim, g.hidden_dim, shexp, g.latent})
        k.mm_in = std::max(k.mm_in, w);
    for (int64_t w : {g.n_heads * g.head_dim, g.dim, g.hidden_dim, shexp, g.gdp_channels(), g.latent,
                      g.gdp_qk_heads * g.gdp_v_dim})
        k.mm_out = std::max(k.mm_out, w);
    bool moe = false, gdp = false, attn = false;
    for (const NcBlockCost& bc : c.blocks) {
        const int sb = p.stage_of_block(bc.mtp ? p.n_trunk : bc.block);
        // (EP: the pair partner runs picks too - a one-card stage's pairing only; a TP stage's members run
        // the block together, no pair-partner booking)
        moe |= bc.n_experts > 0 &&
               (sb == s || ((sb ^ 1) == s && p.stages[(size_t) s].tp == 1 && p.stages[(size_t) sb].tp == 1));
        if (sb != s) continue;
        gdp |= bc.mixer == 'g';
        attn |= bc.mixer != 'g';
    }
    if (moe) {
        k.moe_in = std::max(g.dim, g.latent);
        k.moe_items = (int64_t) max_T * g.topk * g.expert_hidden;
    }
    size_t gdp_ws = 0;
    if (gdp) {   // the tier is the card's (gdp_chunk_path at bind): the largest workspace any tier takes
        k.gdp_rh = g.gdp_qk_heads;
        for (int t : {(int) kernels::GdpChunkTier::Fma, (int) kernels::GdpChunkTier::Sm75}) {
            ops::KernelScratchShape kt = k;
            kt.gdp_tier = t;
            gdp_ws = std::max(gdp_ws, ops::nc_kernel_scratch_bytes(p.stages[(size_t) s].dev, kt));
        }
    }
    if (attn) k.mqa_heads = (int) g.n_heads, k.mqa_dim = (int) g.head_dim, k.mqa_topk = (int) g.idx_topk;
    return std::max(gdp_ws, ops::nc_kernel_scratch_bytes(p.stages[(size_t) s].dev, k));
}

// the read's grouped expert products (ops::moe_read_reserve): on a card with MoE blocks and on its pair partner
inline size_t stage_read_bytes(const NcPlacement& p, const NcCosts& c, const loader::Geometry& g, int s, size_t max_T) {
    if (!dev::switches().moe_read) return 0;
    const int fs = c.ep ? pair_partner(p, s) : -1;
    for (const NcBlockCost& b : c.blocks) {
        const int sb = p.stage_of_block(b.mtp ? p.n_trunk : b.block);
        if (b.n_experts > 0 && (sb == s || (fs >= 0 && sb == fs)))
            return ops::moe_read_bytes((size_t) g.dim, (size_t) g.n_experts, (size_t) g.topk, (size_t) g.latent,
                                       (size_t) g.expert_hidden, max_T);
    }
    return 0;
}

namespace sm = saguaro::model;

inline constexpr const char* kFamily = "nemochonk";
inline constexpr int kMaxDraftDepth = 3;   // the MTP head's trained depth (params.json mtp.depth)

inline int64_t answer_reserve_cells(std::string_view family) {
    for (const saguaro::config::FamilyAnswerReserve& row : saguaro::config::kAnswerReserve)
        if (family == row.family) return row.cells;
    return 32768;   // no nemochonk row yet; PLAN-nemochonk section 7's compiled value
}

// nc_state.hpp's layout as the runtime's StateParts (names, shapes, tiers, the block each belongs to)
inline std::vector<sm::StatePart> state_parts(const StateLayout& lay) {
    std::vector<sm::StatePart> out;
    for (const PartDesc& d : lay.parts) {
        sm::StatePart p;
        p.name = d.name;
        p.tiers = d.tier;
        p.bytes_per_cell = d.per_cell;
        p.fixed_bytes = d.fixed;
        p.layers = d.block >= 0 ? sm::LayerRange{d.block, d.block + 1} : sm::LayerRange{};
        out.push_back(p);
    }
    return out;
}

inline sm::ModelSpec empty_spec() {
    sm::ModelSpec s;
    s.info.family = kFamily;
    s.info.architecture = "nemochonk";
    return s;
}

// The per-(row, token) forward workspace the Model's layer walk holds (nc_model.cpp's scratch), re-derived from
// the geometry: the stream stack x3, the f32 activations, the GDP's qkv / conv / core rows, the attention's q /
// o rows and one row's logits.  The model's own sizing until the planner sizes it (the seat's note).
inline uint64_t per_slot_bytes(const loader::Geometry& g) {
    const int64_t E = g.dim, S = g.n_stream, C = g.gdp_channels();
    const int64_t hv = g.gdp_qk_heads * g.gdp_v_dim, attn = g.n_heads * g.head_dim;
    const int64_t f32 = 3 * S * E + 8 * E + 3 * C + 4 * hv + 2 * attn + g.idx_heads * g.idx_dim +
                        std::max<int64_t>(g.hidden_dim, g.expert_hidden) + g.vocab_size;
    return (uint64_t) f32 * 4;
}

// The placement as the runtime's report (model.hpp's Placement): a stage a card - its blocks' dense weights and
// routed experts (all of them on the card: NcOptions::residency off, the factory's default), the head and the MTP
// block on the last; its scratch carve at the factory's planned shape (NcOptions' max_chunk / max_rows x max_width /
// score_budget, the context), as bind() carves it.  The parts' cards: part_devices().
inline sm::Placement placement_report(const NcPlacement& pl, const NcCosts& c, const loader::Geometry& g, int64_t ctx) {
    const NcOptions o;
    sm::Placement r;
    r.layout = std::string(layout_name(pl.layout)) + " (" + pl.row + ")";
    for (int s = 0; s < pl.n(); ++s) {
        const NcStage& st = pl.stages[(size_t) s];
        const bool last = s + 1 == pl.n();
        const NcStageNeed need = stage_need(pl, c, s);
        sm::DevicePlace d;
        d.dev = st.dev;
        d.numa = st.numa;
        d.layers = sm::LayerRange{st.b0, st.b1};
        d.role = "stage " + std::to_string(s) + " blocks " + std::to_string(st.b0) + "-" + std::to_string(st.b1) +
                 (last ? " + head" + std::string(g.has_mtp ? " + mtp" : "") : "");
        // the trunk's routed experts as the card's cache (stage_cache: the host sizes the slots into what is left);
        // the stream stage the residency's reads use, booked with it
        const NcStageCache kc = stage_cache(pl, c, s);
        d.weight_bytes = need.dense + need.experts - kc.experts;
        d.cache_slot_bytes = kc.slots ? slot_booked(kc.slot_bytes) : 0;
        d.cache_slots = kc.slots;
        d.cache_min_slots = (kc.slots + kCacheFloorDiv - 1) / kCacheFloorDiv;
        const size_t max_T = (size_t) std::max(o.max_chunk, o.max_rows * o.max_width);
        const uint64_t carve =
            plan_scratch(g, stage_shape(g, st.b0, st.b1, last, (int) max_T, o.max_rows, ctx, o.score_budget)).total;
        const NcStageBuffers bufs = stage_buffers(pl, c, g, s, max_T, o.mqa_splits);
        d.work_bytes = carve + bufs.total();
        d.slack_bytes = need.slack + upload_slack(carve) + bufs.slack + (kc.slots ? 2ull << 20 : 0);   // (the carve: one allocation; the cache's last chunk)
        d.scratch_bytes = bufs.kernel_scratch + stage_kernel_scratch(pl, c, g, s, max_T) +
                          head_tiles(c, s, pl.n(), NcModel::kHeadTile) + stage_split_pool_bytes(pl, c, s, max_T) +
                          stage_ep_bytes(pl, c, g, s, max_T) + stage_read_bytes(pl, c, g, s, max_T) +
                          (dev::switches().step == 2 ? kStepRecs * kStepRecBytes : 0);
        if (dev::mem_log())
            std::fprintf(stderr, "[nemochonk] books card %d, MiB: dense %llu, fixed experts %llu, slack %llu, walk scratch %llu, buffers %llu + "
                         "%llu, kernel scratch %llu + %llu, head tiles %llu, split pool %llu, expert parallel %llu, grouped reads %llu, "
                         "a slot %llu B of %llu, %lld slots\n", st.dev, (unsigned long long) need.dense >> 20,
                         (unsigned long long) (need.experts - kc.experts) >> 20, (unsigned long long) d.slack_bytes >> 20,
                         (unsigned long long) carve >> 20, (unsigned long long) bufs.total() >> 20, (unsigned long long) bufs.slack >> 20,
                         (unsigned long long) bufs.kernel_scratch >> 20, (unsigned long long) stage_kernel_scratch(pl, c, g, s, max_T) >> 20,
                         (unsigned long long) head_tiles(c, s, pl.n(), NcModel::kHeadTile) >> 20,
                         (unsigned long long) stage_split_pool_bytes(pl, c, s, max_T) >> 20,
                         (unsigned long long) stage_ep_bytes(pl, c, g, s, max_T) >> 20,
                         (unsigned long long) stage_read_bytes(pl, c, g, s, max_T) >> 20, (unsigned long long) kc.slot_bytes,
                         (unsigned long long) d.cache_slot_bytes, (long long) kc.slots);
        d.cache_stream_bytes = kc.stream + kc.stream_slack;   // (only a card short of its experts streams)
        d.cache_stream_fixed_bytes = kc.stream_fixed;
        d.cache_stream_expert_bytes = kc.stream_expert;
        d.cache_stream_width = kc.width;
        d.cache_stream_turns = 2;
        // the hand-off to the next stage across sockets bounces through pinned host slots (nc_comm.hpp's NcHandoff:
        // 2 x 8 MiB); a peer copy holds none
        if (!last && st.handoff == ex::CommKind::HostBounce) d.host_bytes = 2ull * (8ull << 20);
        d.host_bytes += kc.pin;   // (the pinned ring: host RAM, booked whether or not the card streams - 27 MB)
        r.devices.push_back(d);
    }
    {   // the RAM tier: every trunk expert at most; the plan grants what no card holds and the room allows
        // (SAGUARO_NC_EXPERT_TIER: in runtime/experts' store, within the grant; else this family's own copies, all of them)
        constexpr uint64_t page = saguaro::experts::kPage;
        uint64_t largest = 0;
        for (const NcBlockCost& b : c.blocks) {
            if (b.mtp || b.n_experts <= 0) continue;
            const uint64_t one = (b.expert_bytes + kExpertAlign + page - 1) / page * page;
            r.expert_ram_bytes += one * (uint64_t) b.n_experts;
            largest = std::max(largest, one);
        }
        if (expert_tier_on()) r.expert_file_bytes = largest * (uint64_t) expert_file_slots();
    }
    r.logits_dev = pl.head_dev();
    r.notes = pl.notes;
    // PLAN-speed-matrix-141's step 3: the engine says its layout at load - which cards share the matrices
    // (each stage's TP group and its blocks), the head, and the switches the placement priced under (ep,
    // pair-split); the runner matches the arm it asked for against this line, and an arm whose line does
    // not match what was asked is NOT-RUN, never a number
    std::string lay = "layout: name=" + r.layout + " stages=";
    for (int s = 0; s < pl.n(); ++s) {
        const NcStage& st = pl.stages[(size_t) s];
        if (s) lay += ";";
        lay += std::to_string(s) + ":[";
        for (int rk = 0; rk < st.n_members(); ++rk) {
            if (rk) lay += ",";
            lay += std::to_string(st.member_dev(rk));
        }
        lay += "]b" + std::to_string(st.b0) + "-" + std::to_string(st.b1);
        if (st.tp > 1) lay += "tp" + std::to_string(st.tp);
    }
    lay += " head=" + std::to_string(pl.head_dev());
    lay += std::string(" mtp=") + (g.has_mtp ? "on" : "off");
    lay += std::string(" ep=") + (c.ep ? "on" : "off");
    lay += std::string(" pair-split=") + (c.pair_split ? "on" : "off");
    r.notes.push_back(lay);
    return r;
}

inline sm::ModelSpec describe_loaded(const loader::Loaded& L, bool mtp_on = true, bool windows = true,
                                     const NcPlacement* placed = nullptr) {
    const loader::Geometry& g = L.geo;
    const loader::ModelSpec ls = loader::describe(g, L.expert, L.dense, L.metadata_only ? nullptr : &L.tensor_types);
    sm::ModelSpec s = empty_spec();
    s.info.name = ls.name;
    s.info.trained_context = ls.context;
    s.info.vocab = ls.vocab;
    s.info.layers = ls.trunk_blocks;

    sm::Caps& c = s.caps;
    c.read_beside = true;
    c.keep_read = true;
    c.layer_pause = true;
    c.images = false;   // the vision fact: describe() turns it on when cfg.mmproj names a readable mmproj
                        // (host-pictures-141 step 2; N1.6's external-tower note is the card path's follow-up)
    c.kv_host_tier = true;
    c.parallel = {sm::ParallelMode::layer_split, sm::ParallelMode::cpu_lane};
    if (ls.mtp) c.drafts = {sm::DraftKind::mtp};
    c.turbo = {};

    const std::string dq = ls.dense_quant;
    s.must.push_back({"trunk", (uint64_t) std::max<int64_t>(0, ls.dense_trunk), dq, {0, ls.trunk_blocks}});
    if (ls.mtp)
        s.must.push_back({"mtp", (uint64_t) std::max<int64_t>(0, ls.dense_mtp), dq,
                          {ls.trunk_blocks, ls.trunk_blocks + 1}});
    s.must.push_back({"head", (uint64_t) std::max<int64_t>(0, ls.head_bytes), dq, {0, 0}});

    // the routed experts, one group per MoE block: each block's own up / down types size its expert (the
    // published files mix them per block - F2's map, the Q2_K pair's up MXFP4 / down Q2_K); a block the
    // file's map does not carry (the sidecar topology's MTP block) keeps the file-level expert quant.
    // Nano's uniform file lands the same number either way (its one quant sizes both halves)
    const int64_t per_matrix = g.latent * g.expert_hidden;
    for (const loader::Block& b : g.blocks) {
        if (b.ffn != 'm') continue;
        sm::ExpertGroup e;
        e.layers = {b.index, b.index + 1};
        e.n = (int) g.n_experts;
        const loader::ExpertPair* ep = nullptr;
        for (const loader::ExpertPair& p : L.expert_blocks)
            if (p.block == b.index) ep = &p;
        uint64_t bytes = (uint64_t) std::max<int64_t>(0, ls.expert_bytes);
        std::string quant = ls.expert_quant;
        if (ep) {
            const uint64_t up = (uint64_t) loader::quant_for(ep->up).bytes((uint64_t) per_matrix);
            const uint64_t dn = (uint64_t) loader::quant_for(ep->down).bytes((uint64_t) per_matrix);
            if (up && dn) {
                bytes = up + dn;
                if (ep->up != ep->down || ep->up != ls.expert_quant) quant = ep->up + "/" + ep->down;
            }
        }
        e.bytes_per_expert = bytes;
        e.quant = quant;
        e.staging_bytes = bytes * (uint64_t) g.topk;   // one token's picks in flight
        s.experts.push_back(e);
    }

    // the state parts: nc_state.hpp's layout, one part per block (a layer split places each on its card;
    // a TP placement's parts per member - PLAN-nc-speed-ep).  The layout's TP width comes from the
    // placement's groups - which must be one width (bind refuses a mixed-width placement by name,
    // nc_model.cpp); describe-only, but the guard keeps the spec honest about what bind will refuse: a
    // mixed-width placement is described at the unsplit width (the parts every single / layer-split bind
    // builds), not at stage 0's
    int tp = 1;
    if (placed && !placed->stages.empty()) {
        tp = placed->stages[0].n_members();
        for (const NcStage& st : placed->stages)
            if (st.n_members() != tp) tp = 1;
    }
    const StateLayout lay = make_layout(g, false, false, mtp_on && ls.mtp, windows, 1 + kMaxDraftDepth, tp);
    s.state = state_parts(lay);
    if (placed) {
        const std::vector<int> devs = part_devices(lay, *placed);
        for (size_t i = 0; i < s.state.size(); ++i) s.state[i].dev = devs[i];
    }
    const uint64_t slot = per_slot_bytes(g);
    s.scratch = [slot](const sm::StepShape& sh) { return slot * (uint64_t) std::max(1, sh.rows) * (uint64_t) std::max(1, sh.width); };
    s.det = sm::DeterminismClass::E1;
    s.answer_reserve = answer_reserve_cells(kFamily);
    return s;
}

// ARCH 3's describe(): the pack is the GGUF (a single shard; the loader names a split file's refusal). The
// two-file layout: a pack without the MTP block plus mtp_pack declares the MTP block too (the reader checks
// the second file's tensors; the declaration counts them like the one file's).
inline sm::ModelSpec describe(const sm::ModelConfig& cfg) {
    try {
        dev::settle(cfg.devices);
        loader::Loaded L = loader::load(cfg.pack, "", "", "");
        std::optional<loader::MtpLoaded> M;
        if (!L.geo.has_mtp && !cfg.mtp_pack.empty()) {
            M = loader::load_mtp(cfg.mtp_pack, L.geo);
            L.geo = loader::with_mtp_block(L.geo);
            for (const auto& kv : M->tensor_types) L.tensor_types[kv.first] = kv.second;
        }
        // the placement over the config's device set (bind() places with the same function); a set the family
        // cannot place on reports a placement with no card and the reason
        NcCosts costs = price(L, M ? &*M : nullptr);
        costs.head_split = NcModel::head_split_on(costs.head_type, costs.head_in);   // (bind's split)
        if (cfg.drafter && L.geo.has_mtp) costs.head += NcModel::draft_vocab_bytes(costs.head_type, costs.head_in, costs.head_rows);
        costs.pair_split = NcModel::pair_split_on();
        costs.ep = NcModel::ep_on();
        NcPlacement pl;
        const std::string why = place_config(cfg, costs, L.geo, &pl, serving_balance(cfg, L.geo));
        if (why.empty()) {
            // a TP placement (PLAN-nc-speed-ep): the pair split is the layer split's pair mechanism - a
            // group's members run the block together, not across stages - so the booking prices it off.
            // The expert parallel is wired within the group's pair (bind's MoE build: the group's rank 1
            // is the far card of each MoE layer's pool pick, both members compute their picks at once),
            // so it stays priced on for a pair group; a wider group keeps the experts whole on rank 0
            // (priced off - the member booking's whole-experts line)
            for (const NcStage& st : pl.stages)
                if (st.n_members() > 1) {
                    costs.pair_split = false;
                    if (st.n_members() != 2) costs.ep = false;
                }
        }
        sm::ModelSpec s = describe_loaded(L, cfg.drafter, cfg.drafter || cfg.lookup, why.empty() ? &pl : nullptr);
        if (!cfg.drafter) s.caps.drafts.clear();   // the drafter off: its parts left the layout above
        // host-pictures-141 step 2: the vision fact - the published mmproj's geometry sizes the loan and
        // the tokens-per-picture rule (the seat's contract); absent or unreadable: the family serves no
        // pictures and the host's handshake reports images off (bind refuses a file that is there but
        // broken, by name)
        if (!cfg.mmproj.empty()) {
            std::string verr;
            uint64_t peak = 0;
            int tokens = 0;
            if (mmproj_facts(cfg.mmproj, peak, tokens, verr) && peak > 0 && tokens > 0) {
                s.caps.images = true;
                sm::VisionSpec v;
                v.peak_bytes = peak;
                v.tokens_per_picture = tokens;
                v.served = true;   // (NcTower encodes on the CPU: on_card stays false, no loan)
                s.vision = v;
            }
        }
        if (why.empty()) {
            s.placement = placement_report(pl, costs, L.geo, cfg.max_context > 0 ? cfg.max_context : L.geo.context);
        } else {
            s.placement = sm::Placement{};
            s.placement->layout = "none";
            s.placement->notes.push_back("nemochonk: " + why);
        }
        return s;
    } catch (const std::exception&) {
        return empty_spec();
    }
}

}  // namespace nemochonk::model
