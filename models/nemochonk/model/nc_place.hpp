// models/nemochonk/model/nc_place.hpp - the NemoChonk family's placement (PLAN-nemochonk N1.2; ARCH 6).
//
// Pure: the pack's priced blocks + an exec::Plan (exec::choose's answer, or a layout row) in, the family's
// placement out - which card runs which trunk blocks, where the head and the MTP block sit, which card each
// state part lives on, the CPU-lane workers per NUMA node, and the per-card memory arithmetic the fit, the
// expert residency (N1.3) and the run tool read.  No allocation, no device: nc_model.cpp binds a placement.
//
// The design is QFN's layer split (engines/qfn src/exec/split_search.cpp: the stage per card, the candidate
// ranges priced from the pack's own bytes before load, the last stage holding the head) on the runtime's
// exec::choose (runtime/exec/choose.hpp): the card SET, its order and every hand-off's link (exec::pick_comm:
// NVLink, P2P within a socket pair, the host bounce across sockets or without P2P) are exec's; the cut is
// priced by bytes because NemoChonk's blocks are not alike (a shortcut-MoE block is ~13x a GDP-only block at
// Nano) - exec's split_layers counts layers.  NemoChonk declares layer_split + cpu_lane only (no TP / EP until
// P9), so an exec stage of several cards with tp = ep = 1 (exec's socket-pairs answer for mangonel with TP and
// EP off) is cut further, one card a stage, in exec's order.  A peer-tier plan (Paul: P40 + GTX 1080) runs on
// the main card alone (PLAN-nemochonk section 6: "GTX 1080 never"); the note says so.
//
// The CPU lane (N1.3's RAM-tier experts) gets one worker group per NUMA node that holds a card (QFN / DS4: the
// lane's threads on the node of the card they serve - CTX-3a puts the RAM tier's rows on the same node); a card
// with no NUMA figure is served by node 0's group.
//
// The state parts are one per block (nc_state.hpp), so each lives on its block's card: kv.<b> / index_keys.<b>
// / index_scales.<b> / gdp.<b> / gdp_window.<b> on stage_of_block(b)'s card, mtp_h and the MTP block's parts on
// the last stage's (the MTP head shares the head), nc_meta in host memory.
#pragma once

#include "nemochonk/loader/gguf_loader.hpp"
#include "nemochonk/kernels/mm_route.hpp"
#include "nemochonk/kernels/mqa.hpp"
#include "nemochonk/moe/moe_act.hpp"
#include "nemochonk/moe/moe_types.hpp"
#include "saguaro/exec/choose.hpp"
#include "saguaro/exec/comm.hpp"
#include "saguaro/model/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>

namespace nemochonk::model {

namespace ex = saguaro::exec;

enum class NcLayout { single, layer_split, tp, tp_stages };

inline const char* layout_name(NcLayout l) {
    switch (l) {
        case NcLayout::single: return "single";
        case NcLayout::layer_split: return "layer-split";
        case NcLayout::tp: return "tp";
        case NcLayout::tp_stages: return "tp-stages";
    }
    return "?";
}

// ---- the pack's prices (the exact tensor bytes; QFN's carve prices a range the same way) ----------------

struct NcBlockCost {
    int block = -1;
    bool mtp = false;
    char mixer = 'g', ffn = 'n';
    uint64_t dense = 0;          // every tensor of the block but the routed experts
    uint64_t experts = 0;        // the routed experts (both projections, all of them)
    int n_experts = 0;           // 0: no routed MoE in the block
    uint64_t expert_bytes = 0;   // one expert: its up rows + its down rows
    uint64_t slack = 0;          // the device allocator's rounding of its tensors' uploads (one allocation each)
    uint64_t moe_ffn = 0;        // an expert's hidden width (ffn_up_exps' second dimension); 0: no routed MoE
    // the pair split (nc_model.cpp bind's split groups, all Q8_0: the input projections, attn_output, the dense
    // FFN): the rows past each weight's out/2 live on the pair partner; the widest group's input / far / own rows
    uint64_t split_far = 0;
    // the split's two uploads' rounding over the whole one's: own_slack on the block's stage (upload_slack(own) -
    // upload_slack(whole), may be < 0), far_slack on the partner (upload_slack(far))
    int64_t split_own_slack = 0;
    uint64_t split_far_slack = 0;
    int64_t sp_in = 0, sp_far_rows = 0, sp_own_rows = 0;
    // PLAN-nc-speed-ep's TP cut (tp / tp_stages): the block's dense bytes the group's plan splits across
    // its members - the mixer's head-cut projections (the GDP k/v's r whole segments each), attn_output's
    // input columns, the dense FFN's up rows / down columns (nc_tp_comm.hpp's nc_tp_plan) - at whole width;
    // every member holds tp_split / tp of it plus the block's whole dense (the norms, the DSA layer's MQA
    // k/v and the indexer, the MoE block's router / latent / shared expert - replicated, both members run
    // them on the replicated residual).  Exact for the types whose rows are whole at the cut width (F32 /
    // BF16 always; Q8_0 when the member's width is a multiple of its 32-block - the published shapes are;
    // the K-quants' 256-block likewise once place_tp has refused the pairs that do not cut - PLAN-nc-tp-
    // col-cut: the member's gather is row_bytes at the cut width, whole / tp of it exactly when the
    // member's width is a whole number of the type's blocks)
    uint64_t tp_split = 0;
    // PLAN-nc-tp-col-cut: the block's column-cut tensors (nc_tp_plan's o / f cut) with the ggml type and
    // the input width the group's members would gather: attn_output.weight (every trunk block), the dense
    // FFN's ffn_down.weight ('d' blocks); input 0 when the block carries none.  place_tp asks
    // moe::col_cut_ok of the member's range (in / tp wide) before it chooses a pair - a member's columns
    // must be a whole number of the type's blocks (the K-quants' 256) or the cut has no host gather
    uint32_t tp_o_type = UINT32_MAX;
    int64_t tp_o_in = 0;
    uint32_t tp_d_type = UINT32_MAX;
    int64_t tp_d_in = 0;
};

struct NcCosts {
    std::vector<NcBlockCost> blocks;   // GGUF block order; the MTP block (if any) last
    uint64_t head = 0;                 // output.weight + output_norm + hc_head_read (the last stage's)
    uint64_t embedding = 0;            // token_embd (host RAM - never a card's, section 4)
    uint64_t head_slack = 0;           // the head's uploads' rounding
    // output.weight alone (its type, rows): the card build splits it by vocab rows over every stage (nc_model.cpp
    // head_parts) when head_split is set - the caller's, from NcModel::head_split_on (price() cannot know the build)
    uint64_t head_w = 0;
    int64_t head_in = 0, head_rows = 0;
    uint32_t head_type = UINT32_MAX;
    bool head_split = false;
    // the card build's pair split and expert parallel over each P2P pair's two stages (pair_partner): the
    // caller's, from NcModel::pair_split_on / ep_on
    bool pair_split = false, ep = false;
    bool native_rows = false;   // a dense matrix of the native route's types (kernels/mm_route.hpp)
    int n_trunk = 0;
    uint64_t trunk_bytes() const {
        uint64_t s = 0;
        for (const NcBlockCost& b : blocks)
            if (!b.mtp) s += b.dense + b.experts;
        return s;
    }
};

inline uint64_t tensor_bytes(const maya::TensorInfo& t) {
    const uint64_t n0 = t.shape.empty() ? 1 : t.shape[0];
    const uint64_t rows = n0 ? t.elements() / n0 : 0;
    const size_t rb = moe::row_bytes(t.type, (size_t) n0);
    return rb ? (uint64_t) rb * rows : t.elements() * 4;
}

// The two-file layout: M (load_mtp's) prices the MTP block from its own file (L.geo carries the block already).
// One upload's rounding by the device allocator (a tensor = one dev::upload = one cudaMalloc / hipMalloc): a large
// allocation takes whole 2 MiB pages, a small one shares a pooled page (its 512 B alignment). An estimate; the host
// counts its state allocations the same way (app/model_host/host_plan.hpp alloc_slack).
inline uint64_t upload_slack(uint64_t bytes) {
    const uint64_t g = bytes >= (1ull << 20) ? (2ull << 20) : 512;
    return (bytes + g - 1) / g * g - bytes;
}

// PLAN-nc-speed-ep: is this block tensor one the group's plan splits across its members (nc_tp_comm.hpp's
// nc_tp_plan)?  Both mixers: attn_q (the head cut) and attn_output (its input columns - the member's
// heads' rows); the dense FFN: ffn_up's rows / ffn_down's columns.  A GDP block only: the k / v / beta /
// alpha / gate projections and the conv (the k / v's r = 3 whole segments each, gdp.hpp:14's column
// order), the per-head biases, and ssm_norm when it carries one row a head ((h, v) - the (v) broadcast
// form is whole).  A DSA block's attn_k / attn_v are the MQA head (whole, replicated over the group) and
// its indexer tensors are replicated - both members run them on the replicated residual.  The MoE
// block's router / latent / shared expert are replicated too (the EP design: both members pick at once).
inline bool tp_split_tensor(char mixer, const std::string& name, const maya::TensorInfo& ti, int64_t gdp_heads) {
    const auto suffix = [&name](const char* s) {
        const size_t n = std::strlen(s);
        return name.size() >= n && name.compare(name.size() - n, n, s) == 0;
    };
    if (suffix("attn_q.weight") || suffix("attn_output.weight")) return true;
    if (suffix("ffn_up.weight") || suffix("ffn_down.weight")) return true;
    if (mixer != 'g') return false;
    if (name.find("indexer.") != std::string::npos) return false;
    if (suffix("attn_k.weight") || suffix("attn_v.weight")) return true;
    if (suffix("ssm_beta.weight") || suffix("ssm_alpha.weight") || suffix("ssm_dt.bias") ||
        suffix("ssm_a.weight") || suffix("attn_gate.weight") || suffix("ssm_conv1d.weight"))
        return true;
    if (suffix("ssm_norm.weight"))
        return ti.shape.size() == 2 && gdp_heads > 0 && ti.shape[0] == (uint64_t) gdp_heads;
    return false;
}

// The head's bytes on stage s of n: all of it on the last, or - split - each stage's vocab rows of output.weight
// (nc_model.cpp's cut: rows * s / n ..) and the rest of the head on the last; `slack` its uploads' rounding.
// The split goes over the last stages that share a socket's link: the last two of four, never all four at once.
inline int head_first(int n) { return n >= 4 ? n - 2 : 0; }
inline int64_t head_row(int64_t rows, int s, int n) {   // the first vocab row of stage s's part
    const int f = head_first(n);
    return s <= f ? 0 : rows * (s - f) / (n - f);
}
inline uint64_t head_on(const NcCosts& c, int s, int n, uint64_t* slack = nullptr) {
    const bool split = c.head_split && n > 1 && c.head_rows > 0;
    if (!split) {
        if (slack) *slack = s == n - 1 ? c.head_slack : 0;
        return s == n - 1 ? c.head : 0;
    }
    const int64_t r0 = head_row(c.head_rows, s, n), r1 = head_row(c.head_rows, s + 1, n);
    if (r1 <= r0) {
        if (slack) *slack = 0;
        return 0;
    }
    const uint64_t part = c.head_w / (uint64_t) c.head_rows * (uint64_t) (r1 - r0);
    const uint64_t rest = s == n - 1 ? c.head - c.head_w : 0;
    if (slack) *slack = upload_slack(part) + (s == n - 1 ? c.head_slack - upload_slack(c.head_w) : 0);
    return part + rest;
}

// The split head's tiles (nc_model.cpp Weights::HeadPart, kHeadTile rows): each stage its h tile and logits tile, the
// last (the head's caller) the other parts' logits tiles back.  0 unsplit.
inline uint64_t head_tiles(const NcCosts& c, int s, int n, int tile) {
    if (!c.head_split || n <= 1 || c.head_rows <= 0) return 0;
    const uint64_t t = (uint64_t) tile * 4;
    auto out = [&](int i) { return (uint64_t) (head_row(c.head_rows, i + 1, n) - head_row(c.head_rows, i, n)); };
    if (!out(s)) return 0;
    uint64_t b = t * (uint64_t) c.head_in + t * out(s);
    if (s == n - 1)
        for (int i = 0; i + 1 < n; ++i) b += t * out(i);
    return b;
}

inline NcCosts price(const loader::Loaded& L, const loader::MtpLoaded* M = nullptr) {
    NcCosts c;
    const loader::Geometry& g = L.geo;
    c.n_trunk = g.n_trunk();
    for (const loader::Block& b : g.blocks) {
        NcBlockCost bc;
        bc.block = b.index;
        bc.mtp = b.mtp;
        bc.mixer = b.mixer;
        bc.ffn = b.ffn;
        c.blocks.push_back(bc);
    }
    std::sort(c.blocks.begin(), c.blocks.end(), [](const NcBlockCost& a, const NcBlockCost& b) {
        return a.mtp != b.mtp ? !a.mtp : a.block < b.block;
    });
    auto find = [&](int idx) -> NcBlockCost* {
        for (NcBlockCost& bc : c.blocks)
            if (bc.block == idx) return &bc;
        return nullptr;
    };
    auto add = [&](const std::string& name, const maya::TensorInfo* ti) {
        if (!ti) return;
        const uint64_t bytes = tensor_bytes(*ti);
        c.native_rows |= kernels::mm_route::accepted(ti->type) && name != "token_embd.weight" && name.find("_exps.weight") == std::string::npos;
        if (name.rfind("blk.", 0) == 0) {
            const size_t dot = name.find('.', 4);
            NcBlockCost* bc = dot == std::string::npos ? nullptr : find(std::stoi(name.substr(4, dot - 4)));
            if (!bc) return;
            bc->slack += upload_slack(bytes);
            if (name.find("_exps.weight") != std::string::npos) {
                bc->experts += bytes;
                if (name.find("ffn_up_exps.weight") != std::string::npos && ti->shape.size() > 1)
                    bc->moe_ffn = ti->shape[1];
                bc->n_experts = (int) g.n_experts;
            } else {
                bc->dense += bytes;
                if (tp_split_tensor(bc->mixer, name, *ti, g.gdp_qk_heads)) bc->tp_split += bytes;
                // PLAN-nc-tp-col-cut: the block's column-cut tensors with the type and the input width the
                // group's members would gather (place_tp asks moe::col_cut_ok of the member's range before
                // it chooses a pair)
                const auto ends = [&name](const char* s) {
                    const size_t n = std::strlen(s);
                    return name.size() >= n && name.compare(name.size() - n, n, s) == 0;
                };
                const int64_t in = ti->shape.empty() ? 0 : (int64_t) ti->shape[0];
                if (ends("attn_output.weight")) {
                    bc->tp_o_type = ti->type;
                    bc->tp_o_in = in;
                } else if (ends("ffn_down.weight")) {
                    bc->tp_d_type = ti->type;
                    bc->tp_d_in = in;
                }
            }
        } else if (name == "token_embd.weight") {
            c.embedding += bytes;
        } else {
            c.head += bytes;
            c.head_slack += upload_slack(bytes);
            if (name == "output.weight" && !ti->shape.empty()) {
                c.head_w = bytes;
                c.head_type = ti->type;
                c.head_in = (int64_t) ti->shape[0];
                c.head_rows = c.head_in ? (int64_t) (ti->elements() / (uint64_t) c.head_in) : 0;
            }
        }
    };
    for (const auto& [name, ti] : L.tensors) add(name, ti);
    for (NcBlockCost& bc : c.blocks) {   // the pair split's groups, as bind cuts them
        if (bc.mtp) continue;
        const std::string pf = "blk." + std::to_string(bc.block) + ".";
        auto group = [&](std::initializer_list<const char*> names) {
            int64_t in = 0, fr = 0, orr = 0, own_sl = 0;
            uint64_t far_b = 0, far_sl = 0;
            for (const char* n : names) {
                const auto it = L.tensors.find(pf + n);
                if (it == L.tensors.end() || it->second->type != moe::kTypeQ8_0 || it->second->shape.empty()) return;
                const maya::TensorInfo& t = *it->second;
                in = (int64_t) t.shape[0];
                const int64_t out = in ? (int64_t) (t.elements() / (uint64_t) in) : 0, cut = out / 2;
                const uint64_t rb = moe::row_bytes(t.type, (size_t) in), whole = rb * (uint64_t) out;
                far_b += rb * (uint64_t) (out - cut);
                own_sl += (int64_t) upload_slack(rb * (uint64_t) cut) - (int64_t) upload_slack(whole);
                far_sl += upload_slack(rb * (uint64_t) (out - cut));
                fr += out - cut;
                orr += cut;
            }
            bc.split_far += far_b;
            bc.split_own_slack += own_sl;
            bc.split_far_slack += far_sl;
            bc.sp_in = std::max(bc.sp_in, in);
            bc.sp_far_rows = std::max(bc.sp_far_rows, fr);
            bc.sp_own_rows = std::max(bc.sp_own_rows, orr);
        };
        if (bc.mixer == 'g')
            group({"attn_q.weight", "attn_k.weight", "attn_v.weight", "ssm_beta.weight", "ssm_alpha.weight",
                   "attn_gate.weight"});
        else
            group({"attn_q.weight", "attn_k.weight", "attn_v.weight", "indexer.attn_k.weight", "indexer.proj.weight"});
        group({"attn_output.weight"});
        if (bc.ffn == 'd') {
            group({"ffn_up.weight"});
            group({"ffn_down.weight"});
        }
    }
    if (M)
        for (const auto& [name, ti] : M->tensors) add(name, ti);
    for (NcBlockCost& bc : c.blocks)
        if (bc.n_experts > 0) bc.expert_bytes = bc.experts / (uint64_t) bc.n_experts;
    return c;
}

// ---- the placement -------------------------------------------------------------------------------------

struct NcStage {
    int dev = 0;                              // the engine's device index (exec's); the group's rank 0
    int numa = -1;                            // the card's NUMA node (-1: not placed)
    int b0 = 0, b1 = 0;                       // the trunk blocks [b0, b1) in block order
    ex::CommKind handoff = ex::CommKind::None;   // to the next stage
    // PLAN-nc-speed-ep's TP group (tp / tp-stages): the stage's cards in rank order - the group's members
    // run the stage's blocks together, each its head / column share (nc_tp_comm.hpp's nc_tp_plan), the
    // row-parallel outputs' partial sums meeting in one in-pair all-reduce per sub-layer.  `within` is the
    // in-stage link (the TP2 pair's P2P).  layer_split / single: members empty (the one card `dev`),
    // tp 1, within None - the reads below answer the one-card case.
    std::vector<int> members;
    int tp = 1;
    ex::CommKind within = ex::CommKind::None;
    // expert parallel over a stage pair: this card's part of the pair's routed experts (the two sum to 1)
    double ep_frac = 0.5;
    int n_members() const { return members.empty() ? 1 : (int) members.size(); }
    int member_dev(int r) const { return members.empty() ? dev : members[(size_t) r]; }
};

struct NcLaneNode {
    int node = 0;
    int threads = 1;
    std::vector<int> stages;   // the stages whose RAM-tier experts this group computes
};

struct NcPlacement {
    NcLayout layout = NcLayout::single;
    std::string row;              // "single", "layer-split", or "exec:<rule>"
    std::vector<NcStage> stages;
    std::vector<NcLaneNode> lane;
    int n_trunk = 0;
    std::vector<std::string> notes;

    int n() const { return (int) stages.size(); }
    // the stage of a block: trunk blocks by range, the MTP block (index >= n_trunk) on the last stage
    int stage_of_block(int b) const {
        for (int s = 0; s < n(); ++s)
            if (b >= stages[(size_t) s].b0 && b < stages[(size_t) s].b1) return s;
        return n() - 1;
    }
    int dev_of_block(int b) const { return stages[(size_t) stage_of_block(b)].dev; }
    // every card of the block's stage's TP group, in rank order (the one-card case: the one card)
    std::vector<int> member_devs_of_block(int b) const {
        const NcStage& st = stages[(size_t) stage_of_block(b)];
        std::vector<int> d;
        for (int r = 0; r < st.n_members(); ++r) d.push_back(st.member_dev(r));
        return d;
    }
    int head_dev() const { return stages.back().dev; }
    int lane_node_of_stage(int s) const {
        for (const NcLaneNode& ln : lane)
            for (int x : ln.stages)
                if (x == s) return ln.node;
        return 0;
    }
};

// One card's room for the cut (bytes it may hold of weights), in the stage order the cut fills.
struct NcCard {
    int dev = 0;
    int numa = -1;
    uint64_t room = 0;
};

// The cut by priced bytes (QFN's split search prices each candidate range from the pack): card i takes trunk
// blocks while its running total stays within its room-weighted share of (trunk + head), the last card starts
// with the head and the MTP block counted; every card at least one block, the cut monotone.  Returns the n - 1
// interior cut points (block indices).
inline std::vector<int> cut_by_bytes(const NcCosts& c, const std::vector<uint64_t>& rooms) {
    std::vector<int> cuts;
    const int n = (int) rooms.size(), nb = c.n_trunk;
    if (n <= 1 || nb <= 0) return cuts;
    uint64_t mtp = 0;
    for (const NcBlockCost& b : c.blocks)
        if (b.mtp) mtp += b.dense + b.experts;
    const double total = (double) (c.trunk_bytes() + c.head + mtp);
    double room_sum = 0;
    for (uint64_t r : rooms) room_sum += (double) std::max<uint64_t>(r, 1);
    std::vector<uint64_t> bb((size_t) nb, 0);
    for (const NcBlockCost& b : c.blocks)
        if (!b.mtp && b.block >= 0 && b.block < nb) bb[(size_t) b.block] = b.dense + b.experts;
    int at = 0;
    double acc_share = 0;
    double acc_bytes = 0;
    for (int i = 0; i + 1 < n; ++i) {
        acc_share += total * (double) std::max<uint64_t>(rooms[(size_t) i], 1) / room_sum;
        int take = 0;
        while (at < nb - (n - 1 - i)) {   // leave one block for every later card
            const double next = acc_bytes + (double) bb[(size_t) at];
            // the block that crosses the share goes to whichever side leaves the smaller miss
            if (take > 0 && next > acc_share && next - acc_share >= acc_share - acc_bytes) break;
            acc_bytes = next;
            ++at;
            ++take;
            if (acc_bytes >= acc_share) break;
        }
        cuts.push_back(at);
    }
    return cuts;
}

// Expert parallel over a pair: the first card's part of the pair's expert bytes E that leaves both cards the same
// room (over_* = a card's other bytes less its room), within limits that keep both cards computing.
inline double ep_part(double over_a, double over_b, double E) {
    return E > 0 ? std::min(0.65, std::max(0.35, 0.5 + (over_b - over_a) / (2 * E))) : 0.5;
}

// The cut by each card's WHOLE need (the host's route: `balance` carries each block's state at the serving
// shape): every block's weights + experts + state, the head and the MTP block (+ its state) on the last card,
// `extra[i]` (card i's buffers and margins beside them) - the cut that makes the worst card's need past its room
// smallest (equal rooms: the largest need smallest), ties to the smaller sum of squared overs. QFN's split search
// (engines/qfn/src/exec/split_search.cpp) enumerates candidate ranges priced from the pack against each stage's
// room the same way; this is the exact search for a monotone cut (a DP over prefix sums), the cards and their
// order exec's.  With the pair split on (c.pair_split) and `paired` (the caller's, from the hand-offs: stages
// 2k / 2k+1 over a peer copy), the cut prices the pair split the way stage_need books it - a paired card holds
// its blocks' own rows less their far rows plus its partner's far rows, each part's upload rounding (split_own_slack
// on the owner, split_far_slack on the partner) - so a plan that fits with the split is not refused by a cut that
// priced the blocks unsplit; the pair's two cards are then priced together (each needs the other's range).
// Returns the n - 1 interior cut points.
inline std::vector<int> cut_by_need(const NcCosts& c, const std::vector<uint64_t>& rooms,
                                    const std::vector<uint64_t>& balance, const std::vector<uint64_t>& extra = {},
                                    const std::vector<uint8_t>* paired = nullptr) {
    const int n = (int) rooms.size(), nb = c.n_trunk;
    std::vector<int> cuts;
    if (n <= 1 || nb <= 0 || n > nb) return cuts;
    auto bal = [&](int i) { return i >= 0 && (size_t) i < balance.size() ? (double) balance[(size_t) i] : 0.0; };
    const bool split = c.pair_split && paired && paired->size() == (size_t) n;
    std::vector<double> pre((size_t) nb + 1, 0.0), far_acc((size_t) nb + 1, 0.0), far_sl((size_t) nb + 1, 0.0);
    std::vector<int64_t> own_sl((size_t) nb + 1, 0);
    std::vector<double> ex_acc((size_t) nb + 1, 0.0);   // the routed experts (expert parallel shares them over a pair)
    for (const NcBlockCost& b : c.blocks)
        if (!b.mtp && b.block >= 0 && b.block < nb) {
            pre[(size_t) b.block + 1] = (double) (b.dense + b.experts) + bal(b.block);
            far_acc[(size_t) b.block + 1] = split ? (double) b.split_far : 0.0;
            own_sl[(size_t) b.block + 1] = split ? b.split_own_slack : 0;
            far_sl[(size_t) b.block + 1] = split ? (double) b.split_far_slack : 0.0;
            ex_acc[(size_t) b.block + 1] = split && c.ep ? (double) b.experts : 0.0;
        }
    for (int i = 0; i < nb; ++i) {
        pre[(size_t) i + 1] += pre[(size_t) i];
        far_acc[(size_t) i + 1] += far_acc[(size_t) i];
        own_sl[(size_t) i + 1] += own_sl[(size_t) i];
        far_sl[(size_t) i + 1] += far_sl[(size_t) i];
        ex_acc[(size_t) i + 1] += ex_acc[(size_t) i];
    }
    double tail = 0;   // (the MTP block on the last card; the head by head_on)
    for (const NcBlockCost& b : c.blocks)
        if (b.mtp) tail += (double) (b.dense + b.experts) + bal(nb);
    std::vector<double> head((size_t) n);
    for (int i = 0; i < n; ++i) {
        uint64_t sl = 0;
        head[(size_t) i] = (double) head_on(c, i, n, &sl) + (double) sl;
    }
    bool any_room = false;
    for (uint64_t r : rooms) any_room |= r > 0;
    auto room_of = [&](int card) { return any_room ? (double) rooms[(size_t) card] : 0.0; };
    auto W = [&](int f, int e) { return pre[(size_t) e] - pre[(size_t) f]; };
    auto F = [&](int f, int e) { return far_acc[(size_t) e] - far_acc[(size_t) f]; };
    auto OS = [&](int f, int e) { return (double) (own_sl[(size_t) e] - own_sl[(size_t) f]); };
    auto FS = [&](int f, int e) { return far_sl[(size_t) e] - far_sl[(size_t) f]; };
    auto X = [&](int f, int e) { return ex_acc[(size_t) e] - ex_acc[(size_t) f]; };
    auto tail_on = [&](int card) { return card == n - 1 ? tail : 0.0; };
    auto extra_on = [&](int card) { return card < (int) extra.size() ? (double) extra[(size_t) card] : 0.0; };
    // the units the DP fills: a split pair's two cards priced together (each books the other's far rows), else
    // one card on its own
    std::vector<std::pair<int, int>> units;   // (first card, cards: 1 or 2)
    for (int i = 0; i < n;) {
        if (split && (*paired)[(size_t) i] && i + 1 < n && (*paired)[(size_t) i + 1]) {
            units.push_back({i, 2});
            i += 2;
        } else {
            units.push_back({i, 1});
            ++i;
        }
    }
    struct Best { double worst, sq; int from, mid; };
    const double inf = 1e300;
    const int U = (int) units.size();
    // best[u][e]: the first u units' cards over blocks [0, e)
    std::vector<std::vector<Best>> best((size_t) U + 1, std::vector<Best>((size_t) nb + 1, Best{inf, inf, -1, -1}));
    best[0][0] = Best{-inf, 0.0, -1, -1};
    for (int u = 0; u < U; ++u) {
        const int a = units[(size_t) u].first, w = units[(size_t) u].second;
        const int placed = a + w;
        for (int e = placed; e <= nb - (n - placed); ++e)
            for (int f = 0; f < e; ++f) {
                const Best& p = best[(size_t) u][(size_t) f];
                if (p.from < 0 && !(u == 0 && f == 0)) continue;
                if (w == 1) {
                    const double need = W(f, e) + tail_on(a) + head[(size_t) a] + extra_on(a) - room_of(a);
                    const double worst = std::max(p.worst, need);
                    const double sq = p.sq + (need > 0 ? need * need : 0.0);
                    Best& b = best[(size_t) u + 1][(size_t) e];
                    if (worst < b.worst - 1.0 || (worst < b.worst + 1.0 && sq < b.sq)) b = Best{worst, sq, f, -1};
                } else {
                    // Expert parallel evens the pair's bytes at any inner cut: of those that fit as well, the one
                    // whose other bytes (dense weights, state) are even
                    int even = -1;
                    double low = inf, gap = inf;
                    auto needs = [&](int m, double* n0, double* n1) {
                        *n0 = W(f, m) - F(f, m) + F(m, e) + OS(f, m) + FS(m, e) + head[(size_t) a] + extra_on(a) +
                              tail_on(a) - room_of(a);
                        *n1 = W(m, e) - F(m, e) + F(f, m) + OS(m, e) + FS(f, m) + head[(size_t) a + 1] +
                              extra_on(a + 1) + tail_on(a + 1) - room_of(a + 1);
                        const double E = X(f, e);
                        if (!(E > 0)) return 0.0;
                        const double o0 = *n0 - X(f, m), o1 = *n1 - X(m, e), pa = ep_part(o0, o1, E);
                        *n0 = o0 + pa * E;
                        *n1 = o1 + (1 - pa) * E;
                        return std::abs(o0 - o1);
                    };
                    if (X(f, e) > 0) {
                        double n0, n1;
                        for (int m = f + 1; m < e; ++m) needs(m, &n0, &n1), low = std::min(low, std::max(n0, n1));
                        for (int m = f + 1; m < e; ++m)
                            if (const double g = needs(m, &n0, &n1); std::max(n0, n1) <= low + (double) (64 << 20) && g < gap)
                                gap = g, even = m;
                    }
                    for (int m = f + 1; m < e; ++m) {   // the pair's inner cut: card a over [f, m), a+1 over [m, e)
                        if (even >= 0 && m != even) continue;
                        double n0, n1;
                        needs(m, &n0, &n1);
                        const double worst = std::max(std::max(p.worst, n0), n1);
                        const double sq = p.sq + (n0 > 0 ? n0 * n0 : 0.0) + (n1 > 0 ? n1 * n1 : 0.0);
                        Best& b = best[(size_t) u + 1][(size_t) e];
                        if (worst < b.worst - 1.0 || (worst < b.worst + 1.0 && sq < b.sq)) b = Best{worst, sq, f, m};
                    }
                }
            }
    }
    if (best[(size_t) U][(size_t) nb].from < 0) return cuts;
    cuts.assign((size_t) n - 1, 0);
    int e = nb;
    for (int u = U; u > 0; --u) {   // unit u-1's cards cover [f, e) (a pair: [f, m) and [m, e))
        const Best& b = best[(size_t) u][(size_t) e];
        const int f = b.from, m = b.mid;
        const int a = units[(size_t) u - 1].first, w = units[(size_t) u - 1].second;
        if (w == 1) {
            if (a < n - 1) cuts[(size_t) a] = e;
        } else {
            if (a < n - 1) cuts[(size_t) a] = m;
            if (a + 1 < n - 1) cuts[(size_t) a + 1] = e;
        }
        e = f;
    }
    return cuts;
}

inline void lane_plan(NcPlacement& p, const std::vector<int>& cpus_per_node) {
    p.lane.clear();
    const int nodes = std::max<int>(1, (int) cpus_per_node.size());
    for (int s = 0; s < p.n(); ++s) {
        const int node = p.stages[(size_t) s].numa >= 0 && p.stages[(size_t) s].numa < nodes ? p.stages[(size_t) s].numa : 0;
        NcLaneNode* ln = nullptr;
        for (NcLaneNode& x : p.lane)
            if (x.node == node) ln = &x;
        if (!ln) {
            p.lane.push_back(NcLaneNode{});
            ln = &p.lane.back();
            ln->node = node;
            const int cpus = cpus_per_node.empty() ? 1 : cpus_per_node[(size_t) node];
            // one thread of the node stays the step's (the host side of its stages' launches)
            ln->threads = std::max(1, cpus - 1);
        }
        ln->stages.push_back(s);
    }
}

struct NcPlaceOpts {
    std::vector<uint64_t> rooms;       // per card of the plan (exec's order), the bytes it may hold; empty: VRAM
    std::vector<int> cpus_per_node;    // the host's CPUs per NUMA node (empty: one node, one thread)
    std::vector<int> cuts;             // explicit interior cuts (the run tool's --split); empty: by bytes
    std::vector<uint64_t> balance;     // each block's state at the serving shape: the cut by need (cut_by_need)
    std::vector<uint64_t> extra;       // per card, its buffers beside the blocks (cut_by_need); empty: none
};

// PLAN-nc-speed-ep's TP placement (tp / tp-stages).  The plan's stages are the group's stages: "tp" - one
// group over every card (the future NVLink V100s' TP4, when all cards peer); "tp-stages" - each group a
// P2P pair and the pairs pipeline stages (pair A layers 0..k, pair B k+1..), the socket crossed once a
// token, so one chat's decode has all four cards working every step (gl-speed-tp's tp_stages row read for
// this family: saguaro/q1-gl-speed-tp models/glimmer/glm_place.hpp's "mangonel-tp2x2").  The group's
// members run the stage's blocks together, each its head / column share (nc_tp_plan's cut); every member
// pair must be a peer copy - the group's all-reduce is NcTpComm's over P2P, and a pair without it (or an
// NVLink / bounce group, whose Comm is NCCL's) refuses by name.  The cut prices the stages the way the
// layer split's does (cut_by_bytes / cut_by_need over the stages' rooms), each stage's room the least of
// its members'.
inline std::string place_tp(const NcCosts& c, const ex::Plan& plan, const ex::TopologyFacts& topo,
                            const NcPlaceOpts& o, NcPlacement* out) {
    NcPlacement p;
    p.n_trunk = c.n_trunk;
    p.row = std::string("exec:") + plan.rule;
    if (plan.stages.empty()) return "the exec plan has no stage";
    if (c.n_trunk <= 0) return "the pack has no trunk blocks";
    auto fact = [&](int id) -> const ex::DeviceFact* {
        for (const ex::DeviceFact& d : topo.devices)
            if (d.id == id) return &d;
        return nullptr;
    };
    std::vector<std::vector<int>> groups;
    for (const ex::StagePlan& st : plan.stages) groups.push_back(st.devs);
    // a card named twice (the review's nit: an exec::Plan over in.exec could name one card in two stages -
    // the group's all-reduce would then have a member copy to itself)
    {
        std::vector<int> seen;
        for (const auto& g : groups)
            for (int d : g) {
                if (std::find(seen.begin(), seen.end(), d) != seen.end())
                    return "tp: card " + std::to_string(d) + " is named twice in the plan's stages";
                seen.push_back(d);
            }
    }
    const bool is_tp_stages = std::string(plan.rule) == "tp-stages";
    if (is_tp_stages) {
        for (const auto& g : groups)
            if (g.size() != 2)
                return "tp-stages: every stage is a P2P pair (a stage of " + std::to_string(g.size()) +
                       " cards refused)";
    } else if (groups.size() != 1) {
        return "tp: one group over every card (" + std::to_string(groups.size()) + " stages refused)";
    }
    std::vector<NcCard> cards;
    for (const auto& g : groups)
        for (int d : g) {
            const ex::DeviceFact* f = fact(d);
            cards.push_back(NcCard{d, f ? f->numa_node : -1, f ? f->vram_bytes : 0});
        }
    if (!o.rooms.empty()) {
        if (o.rooms.size() != cards.size())
            return "rooms for " + std::to_string(o.rooms.size()) + " cards, the plan has " + std::to_string(cards.size());
        for (size_t i = 0; i < cards.size(); ++i) cards[i].room = o.rooms[i];
    }
    // the groups' in-stage links: every member pair a peer copy (the plan's "TP4/EP4 when all cards peer")
    for (const auto& g : groups)
        for (size_t a = 0; a < g.size(); ++a)
            for (size_t b = a + 1; b < g.size(); ++b) {
                const ex::CommKind k = ex::pick_comm(topo, g[a], g[b]);
                if (k != ex::CommKind::Peer)
                    return "tp: cards " + std::to_string(g[a]) + " and " + std::to_string(g[b]) +
                           " are not a P2P pair (" + std::string(ex::comm_name(k)) +
                           "; the group's all-reduce needs one - an NVLink group's Comm is NCCL's, a later row)";
            }
    // PLAN-nc-tp-col-cut: the group's column cuts must gather whole blocks.  A member's column range of a
    // block's column-cut tensor (attn_output's input columns, the dense FFN down's - nc_tp_plan's o / f
    // cut) is [rank * in/tp, + in/tp); when the group's width does not divide the width, or the member's
    // width is not a whole number of the type's blocks (the K-quants' 256), cut_cols has no host gather
    // for it.  The planner does not choose a pair it knows it cannot cut: one line naming the tensor, the
    // caller's refusal (PLAT-5) - never a load that refuses because of our own plan.
    for (const NcBlockCost& b : c.blocks) {
        if (b.mtp) continue;   // the MTP block runs whole on the last stage's rank 0
        const std::string pf = "blk." + std::to_string(b.block) + ".";
        auto cut_ok = [](uint32_t type, int64_t in, int64_t w) {
            return in > 0 && in % w == 0 && moe::col_cut_ok(type, in, 0, in / w);
        };
        for (const auto& g : groups) {
            const int64_t w = (int64_t) g.size();
            if (w <= 1) continue;
            if (b.tp_o_in > 0 && !cut_ok(b.tp_o_type, b.tp_o_in, w))
                return "tp: " + pf + "attn_output.weight (" + maya::ggml_type_name(b.tp_o_type) + ", " +
                       std::to_string(b.tp_o_in) + " columns) does not cut whole over TP" + std::to_string(w) +
                       " - the member's columns are not a whole number of the type's block";
            if (b.tp_d_in > 0 && !cut_ok(b.tp_d_type, b.tp_d_in, w))
                return "tp: " + pf + "ffn_down.weight (" + maya::ggml_type_name(b.tp_d_type) + ", " +
                       std::to_string(b.tp_d_in) + " columns) does not cut whole over TP" + std::to_string(w) +
                       " - the member's columns are not a whole number of the type's block";
        }
    }
    // the cut: tp-stages cuts the trunk over the pair stages; tp is one stage over every block
    std::vector<int> cuts;
    if (is_tp_stages) {
        const int ns = (int) groups.size();
        if (ns > c.n_trunk)
            return std::to_string(ns) + " stages for " + std::to_string(c.n_trunk) + " trunk blocks";
        std::vector<uint64_t> rooms;
        for (const auto& g : groups) {
            uint64_t r = ~0ull;
            for (int d : g)
                for (const NcCard& cd : cards)
                    if (cd.dev == d) r = std::min(r, cd.room);
            rooms.push_back(r);
        }
        cuts = o.balance.empty() ? cut_by_bytes(c, rooms)
                                 : cut_by_need(c, rooms, o.balance, {}, nullptr);
        if ((int) cuts.size() != ns - 1)
            return "the cut has " + std::to_string(cuts.size()) + " points for " + std::to_string(ns) + " stages";
    }
    int prev = 0;
    for (size_t si = 0; si < groups.size(); ++si) {
        const int end = is_tp_stages ? (si + 1 < groups.size() ? cuts[si] : c.n_trunk) : c.n_trunk;
        if (is_tp_stages && (end <= prev || end > c.n_trunk))
            return "the cut point " + std::to_string(end) + " does not leave stage " + std::to_string(si) +
                   " a block";
        NcStage s;
        s.members = groups[si];
        s.dev = groups[si].front();
        const ex::DeviceFact* f = fact(s.dev);
        s.numa = f ? f->numa_node : -1;
        s.tp = (int) groups[si].size();
        s.within = ex::CommKind::Peer;
        s.b0 = prev;
        s.b1 = end;
        p.stages.push_back(s);
        prev = end;
    }
    for (size_t si = 0; si + 1 < p.stages.size(); ++si)
        p.stages[si].handoff = ex::pick_comm(topo, p.stages[si].dev, p.stages[si + 1].dev);
    p.layout = is_tp_stages ? NcLayout::tp_stages : NcLayout::tp;
    lane_plan(p, o.cpus_per_node);
    for (const std::string& s : plan.notes) p.notes.push_back(s);
    p.notes.push_back(is_tp_stages
                          ? "TP2 per P2P pair x pipeline stages (PLAN-nc-speed-ep): the pair's cards run the "
                            "stage's blocks together (heads / columns split, one in-pair reduce per sub-layer), "
                            "the socket crossed once a token; the experts split across the pair under EP"
                          : "one TP group over every card (PLAN-nc-speed-ep's N-way row: TP4 / EP4 when all "
                            "cards peer)");
    *out = std::move(p);
    return {};
}

// The placement from an exec::Plan over the topology's facts.  Empty string on success, else the refusal's
// words (PLAT-5: the caller names it).
inline std::string place(const NcCosts& c, const ex::Plan& plan, const ex::TopologyFacts& topo,
                         const NcPlaceOpts& o, NcPlacement* out) {
    if (std::string(plan.rule) == "tp" || std::string(plan.rule) == "tp-stages")
        return place_tp(c, plan, topo, o, out);
    NcPlacement p;
    p.n_trunk = c.n_trunk;
    p.row = std::string("exec:") + plan.rule;
    if (plan.stages.empty()) return "the exec plan has no stage";
    if (c.n_trunk <= 0) return "the pack has no trunk blocks";
    std::vector<NcCard> cards;
    auto fact = [&](int id) -> const ex::DeviceFact* {
        for (const ex::DeviceFact& d : topo.devices)
            if (d.id == id) return &d;
        return nullptr;
    };
    const bool peer_tier = std::string(plan.rule) == "peer-tier";
    for (const ex::StagePlan& st : plan.stages) {
        for (int d : st.devs) {
            const ex::DeviceFact* f = fact(d);
            cards.push_back(NcCard{d, f ? f->numa_node : -1, f ? f->vram_bytes : 0});
            if (peer_tier) break;
        }
    }
    if (peer_tier) {
        // exec's main card is its stage's; the peer expert tier is not NemoChonk's (section 6: the 1080 never)
        for (const ex::ExpertHome& h : plan.experts)
            if (h.dev != cards[0].dev) {
                p.notes.push_back("peer-tier plan: NemoChonk runs on the main card alone; card " +
                                  std::to_string(h.dev) + " is not used (PLAN-nemochonk section 6)");
                break;
            }
    }
    if (!o.rooms.empty()) {
        if (o.rooms.size() != cards.size())
            return "rooms for " + std::to_string(o.rooms.size()) + " cards, the plan has " + std::to_string(cards.size());
        for (size_t i = 0; i < cards.size(); ++i) cards[i].room = o.rooms[i];
    }
    const int n = (int) cards.size();
    if (n > c.n_trunk) return std::to_string(n) + " cards for " + std::to_string(c.n_trunk) + " trunk blocks";
    std::vector<int> cuts = o.cuts;
    if (cuts.empty()) {
        std::vector<uint64_t> rooms;
        for (const NcCard& cd : cards) rooms.push_back(cd.room);
        std::vector<uint8_t> paired;
        if (!o.balance.empty() && c.pair_split && n > 1) {
            // the split pairs: consecutive stages whose hand-off is a peer copy (pair_partner's pairing, read
            // before the cut so the need cut can price the split the way stage_need books it)
            paired.assign((size_t) n, 0);
            for (int j = 0; 2 * j + 1 < n; ++j)
                if (ex::pick_comm(topo, cards[(size_t) (2 * j)].dev, cards[(size_t) (2 * j + 1)].dev) == ex::CommKind::Peer)
                    paired[(size_t) (2 * j)] = paired[(size_t) (2 * j + 1)] = 1;
        }
        cuts = o.balance.empty() ? cut_by_bytes(c, rooms)
                                 : cut_by_need(c, rooms, o.balance, o.extra, paired.empty() ? nullptr : &paired);
    }
    if ((int) cuts.size() != n - 1) return "the cut has " + std::to_string(cuts.size()) + " points for " + std::to_string(n) + " cards";
    int prev = 0;
    for (int i = 0; i < n; ++i) {
        const int end = i + 1 < n ? cuts[(size_t) i] : c.n_trunk;
        if (end <= prev || end > c.n_trunk)
            return "the cut point " + std::to_string(end) + " does not leave card " + std::to_string(cards[(size_t) i].dev) +
                   " a block";
        NcStage s;
        s.dev = cards[(size_t) i].dev;
        s.numa = cards[(size_t) i].numa;
        s.b0 = prev;
        s.b1 = end;
        p.stages.push_back(s);
        prev = end;
    }
    for (int i = 0; i + 1 < n; ++i)
        p.stages[(size_t) i].handoff = ex::pick_comm(topo, p.stages[(size_t) i].dev, p.stages[(size_t) i + 1].dev);
    p.layout = n == 1 ? NcLayout::single : NcLayout::layer_split;
    lane_plan(p, o.cpus_per_node);
    for (const std::string& s : plan.notes) p.notes.push_back(s);
    if (n > 1)
        p.notes.push_back(o.balance.empty() ? "the cut priced by bytes (QFN's split search), the cards and links exec's"
                                            : "the cut by each card's whole need at the serving shape (weights, "
                                              "experts, state; QFN's split search), the cards and links exec's");
    *out = std::move(p);
    return {};
}

// exec::choose for the family's shape: no TP, no EP (the family declares layer_split + cpu_lane), the MoE's
// layer count and bytes from the pack.
inline ex::Plan choose_plan(const NcCosts& c, const loader::Geometry& g, const ex::TopologyFacts& topo) {
    ex::ModelShape m;
    m.n_layers = c.n_trunk;
    m.n_experts = (int) g.n_experts;
    m.weights_bytes = c.trunk_bytes() + c.head;
    for (const NcBlockCost& b : c.blocks) m.expert_bytes += b.mtp ? 0 : b.experts;
    m.hidden = (uint64_t) (g.dim * g.n_stream);   // the hand-off carries the three residual streams
    m.act_bytes = 4;                              // f32 streams
    ex::ChooseConfig cfg;
    cfg.allow_tp = false;
    cfg.allow_ep = false;
    return ex::choose(m, topo, cfg);
}

// A layout row's plan over the given cards (the run tool's --layout / --devices): one card, a layer split in
// the listed order, or PLAN-nc-speed-ep's TP rows - "tp": one group over every card (the future NVLink
// V100s' TP4, when all cards peer); "tp-stages": the cards paired in order, a pair a pipeline stage
// (tp_stages' TP2 x 2 - mangonel's 2+2: {0,1} then {2,3}), the links from the facts.
inline ex::Plan row_plan(NcLayout l, const std::vector<int>& devs) {
    ex::Plan p;
    p.rule = l == NcLayout::single   ? "single"
             : l == NcLayout::layer_split ? "layer-split"
             : l == NcLayout::tp           ? "tp"
                                           : "tp-stages";
    if (devs.empty()) return p;
    if (l == NcLayout::single) {
        ex::StagePlan st;
        st.devs = {devs[0]};
        p.stages.push_back(st);
        return p;
    }
    if (l == NcLayout::tp) {
        ex::StagePlan st;
        st.devs = devs;
        p.stages.push_back(st);
        return p;
    }
    if (l == NcLayout::tp_stages) {
        for (size_t i = 0; i < devs.size(); i += 2) {
            ex::StagePlan st;
            // an odd card count leaves the last card a stage of one - place() refuses it by name
            st.devs = i + 1 < devs.size() ? std::vector<int>{devs[i], devs[i + 1]}
                                          : std::vector<int>{devs[i]};
            p.stages.push_back(st);
        }
        return p;
    }
    for (int d : devs) {
        ex::StagePlan st;
        st.devs = {d};
        p.stages.push_back(st);
    }
    return p;
}

// The host's route (ModelConfig: the device set, its facts, the layout): describe() and bind() place with this one
// function, so the parts' cards describe() reports are the cards bind() binds them on.  One device: the single
// layout on it (the factory's shape before placements were reported).  Several: cfg.layout "exec" (the default:
// exec::choose on the host's facts, TP and EP off - choose_plan), "layer-split" (the cards in the listed order) or
// "single" (the first card only); the cut priced by bytes against each card's VRAM figure (equal shares when the
// facts carry none).  A card the facts do not name gets no NUMA node and no VRAM figure.
inline ex::TopologyFacts config_topology(const saguaro::model::ModelConfig& cfg) {
    ex::TopologyFacts t;
    t.links = cfg.topology.links;
    const std::vector<int> devs = cfg.devices.empty() ? std::vector<int>{0} : cfg.devices;
    for (int d : devs) {
        ex::DeviceFact f{d, "", 0, -1, 0, 0};
        for (const ex::DeviceFact& x : cfg.topology.devices)
            if (x.id == d) f = x;
        t.devices.push_back(f);
    }
    return t;
}

inline void ep_parts(const NcCosts& c, const ex::TopologyFacts& topo, const std::vector<uint64_t>& balance, NcPlacement* p);

inline std::string place_config(const saguaro::model::ModelConfig& cfg, const NcCosts& c, const loader::Geometry& g,
                                NcPlacement* out, const std::vector<uint64_t>& balance = {}) {
    const ex::TopologyFacts topo = config_topology(cfg);
    std::vector<int> devs;
    for (const ex::DeviceFact& d : topo.devices) devs.push_back(d.id);
    const std::string lay = cfg.layout.empty() ? (devs.size() > 1 ? "exec" : "single") : cfg.layout;
    ex::Plan plan;
    if (lay == "single" || devs.size() == 1) plan = row_plan(NcLayout::single, {devs[0]});
    else if (lay == "layer-split") plan = row_plan(NcLayout::layer_split, devs);
    else if (lay == "tp") plan = row_plan(NcLayout::tp, devs);
    else if (lay == "tp-stages") plan = row_plan(NcLayout::tp_stages, devs);
    else if (lay == "exec") plan = choose_plan(c, g, topo);
    else return "no NemoChonk layout '" + lay + "' (single, layer-split, tp, tp-stages, exec)";
    NcPlaceOpts o;
    o.balance = balance;
    std::string why = place(c, plan, topo, o, out);
    if (why.empty()) ep_parts(c, topo, balance, out);
    return why;
}

// ---- the per-card memory -------------------------------------------------------------------------------

struct NcStageNeed {
    uint64_t dense = 0;     // the stage's blocks' dense weights (+ the head and MTP dense on the last)
    uint64_t experts = 0;   // all of the stage's routed experts
    int moe_layers = 0;
    uint64_t expert_bytes = 0;   // one expert (the largest of the stage's layers)
    uint64_t slack = 0;          // its uploads' rounding (NcBlockCost::slack, the head's on the last)
};

// The pair partner of stage s (bind's pair split and EP): the other stage of its P2P pair - stages 2k and 2k+1
// when the hand-off between them is a peer copy - else -1.
inline int pair_partner(const NcPlacement& p, int s) {
    const int lo = s & ~1, hi = lo + 1;
    if (s < 0 || hi >= p.n()) return -1;
    return p.stages[(size_t) lo].handoff == ex::CommKind::Peer ? (s == lo ? hi : lo) : -1;
}

// What the stage (rank < 0) or one of its TP members (rank >= 0, PLAN-nc-speed-ep's tp / tp-stages) holds.
// A member of a TP stage books its share of the group's plan: each block's split dense (NcBlockCost::
// tp_split) over tp plus the block's whole dense (the norms, the DSA layer's MQA k/v and the indexer, the
// MoE block's router / latent / shared expert - replicated, both members run them on the replicated
// residual); the routed experts over tp under EP (the in-pair split), whole without it.  The shares round
// UP (the review's nit: a per-member round-down would book less than the member holds when the split
// bytes are not divisible by tp - the published shapes are, and the booking is the conservative side).
// The head stays whole on the last stage's rank 0 for now (the group's vocab split is
// glm_tp_vocab_rows' shape - saguaro/q1-gl-speed-tp:models/glimmer/kernels/glm_tp.hpp:63-71 - a later
// step).  A one-card stage's rank is ignored (its own booking).
inline NcStageNeed stage_need(const NcPlacement& p, const NcCosts& c, int s, int rank = -1) {
    const NcStage& st = p.stages[(size_t) s];
    if (st.tp > 1 && rank >= 0) {
        NcStageNeed n;
        for (const NcBlockCost& b : c.blocks) {
            if (p.stage_of_block(b.mtp ? p.n_trunk : b.block) != s) continue;
            n.dense += (b.tp_split + (uint64_t) st.tp - 1) / (uint64_t) st.tp + (b.dense - b.tp_split);
            n.experts += c.ep ? (b.experts + (uint64_t) st.tp - 1) / (uint64_t) st.tp : b.experts;
            n.slack += b.slack;   // (the member's uploads are more, smaller than the stage's one: the rounding
                                  //  is booked per stage, the pair's two members' sum)
            if (b.n_experts > 0) {
                ++n.moe_layers;
                n.expert_bytes = std::max(n.expert_bytes, b.expert_bytes);
            }
        }
        uint64_t hs = 0;
        const uint64_t h = head_on(c, s, p.n(), &hs);
        if (rank == 0) {
            n.dense += h;
            n.slack += hs;
        }
        return n;
    }
    NcStageNeed n;
    for (const NcBlockCost& b : c.blocks) {
        if (p.stage_of_block(b.mtp ? p.n_trunk : b.block) != s) continue;
        n.dense += b.dense;
        n.experts += b.experts;
        n.slack += b.slack;
        if (b.n_experts > 0) {
            ++n.moe_layers;
            n.expert_bytes = std::max(n.expert_bytes, b.expert_bytes);
        }
    }
    uint64_t hs = 0;
    n.dense += head_on(c, s, p.n(), &hs);
    n.slack += hs;
    const int fs = c.pair_split ? pair_partner(p, s) : -1;
    if (fs >= 0)   // (the split rows: its own blocks' far rows on the partner, the partner's on this card)
        for (const NcBlockCost& b : c.blocks) {
            if (b.mtp) continue;
            const int sb = p.stage_of_block(b.block);
            if (sb == s) n.dense -= b.split_far, n.slack = (uint64_t) ((int64_t) n.slack + b.split_own_slack);
            else if (sb == fs) n.dense += b.split_far, n.slack += b.split_far_slack;
        }
    return n;
}

// The pairs' expert parts (NcStage::ep_frac) by what else each card holds, as cut_by_need priced them.
inline void ep_parts(const NcCosts& c, const ex::TopologyFacts& topo, const std::vector<uint64_t>& balance, NcPlacement* p) {
    if (!c.ep || balance.empty()) return;
    auto over = [&](int s) {
        const NcStage& st = p->stages[(size_t) s];
        double o = (double) stage_need(*p, c, s).dense;
        for (const NcBlockCost& b : c.blocks) {
            const int at = b.mtp ? p->n_trunk : b.block;
            if (p->stage_of_block(at) != s) continue;
            if (b.mtp) o += (double) b.experts;   // (whole on its card)
            if ((size_t) at < balance.size()) o += (double) balance[(size_t) at];
        }
        for (const ex::DeviceFact& d : topo.devices)
            if (d.id == st.dev) o -= (double) d.vram_bytes;
        return o;
    };
    for (int s = 0; s + 1 < p->n(); s += 2) {
        if (pair_partner(*p, s) != s + 1) continue;
        double E = 0;
        for (const NcBlockCost& b : c.blocks)
            if (!b.mtp && (p->stage_of_block(b.block) | 1) == s + 1) E += (double) b.experts;
        const double pa = ep_part(over(s), over(s + 1), E);
        p->stages[(size_t) s].ep_frac = pa;
        p->stages[(size_t) s + 1].ep_frac = 1 - pa;
    }
}

// The pair split's staging (nc_split.hpp: four roles a card, grown at bind): as the partner of the pair's other
// stage its input and far rows, as the owner of its own splits their far rows back and its own rows.
inline uint64_t stage_split_pool_bytes(const NcPlacement& p, const NcCosts& c, int s, size_t max_T) {
    const int fs = c.pair_split ? pair_partner(p, s) : -1;
    if (fs < 0) return 0;
    int64_t in_f = 0, fr_f = 0, fr_o = 0, or_o = 0;
    for (const NcBlockCost& b : c.blocks) {
        if (b.mtp || !b.split_far) continue;
        const int sb = p.stage_of_block(b.block);
        if (sb == fs) in_f = std::max(in_f, b.sp_in), fr_f = std::max(fr_f, b.sp_far_rows);
        if (sb == s) fr_o = std::max(fr_o, b.sp_far_rows), or_o = std::max(or_o, b.sp_own_rows);
    }
    uint64_t n = 0;
    for (int64_t rows : {in_f, fr_f, fr_o, or_o}) {
        const uint64_t b = (uint64_t) rows * max_T * 4;
        n += b + upload_slack(b);
    }
    return n;
}

// Expert parallel's work buffers (nc_ops_gpu.cu ep_far, reserved at bind for every pair EP was planned on): on the
// far card the picks' work list, the latent, the expert hidden rows and the slots; on the owner the slots back.
// The far card: under a TP group the group's own rank 1 (the within-a-group split - PLAN-nc-speed-ep; the
// stage's report describes rank 0's card, so only the owner role is booked here, the far's buffers sitting
// on the group's other member as its cut weights do), under the layer split the pair partner's stage.  A
// group wider than 2 keeps the experts whole on rank 0 (the combine is the pair's).
inline uint64_t stage_ep_bytes(const NcPlacement& p, const NcCosts& c, const loader::Geometry& g, int s, size_t max_T) {
    const NcStage& st = p.stages[(size_t) s];
    const bool group_pair = c.ep && st.n_members() == 2;
    const int fs = c.ep && !group_pair ? pair_partner(p, s) : -1;
    if (fs < 0 && !group_pair) return 0;
    bool own = false, far_side = false;
    for (const NcBlockCost& b : c.blocks) {
        if (b.mtp || b.n_experts <= 0) continue;
        const int sb = p.stage_of_block(b.block);
        own |= sb == s;
        if (fs >= 0) far_side |= sb == fs;
    }
    const moe::ActSizes A = moe::act_sizes((size_t) g.dim, (size_t) g.n_experts, (size_t) g.topk, (size_t) g.latent,
                                           (size_t) g.expert_hidden, max_T);
    auto one = [](size_t b) { return (uint64_t) b + upload_slack(b); };
    uint64_t n = 0;
    if (far_side) n += 3 * one(A.ids) + 2 * one(A.offsets) + one(A.latent) + one(A.a) + one(A.slots);
    if (own) n += one(A.slots);
    return n;
}

// How many of a layer's n experts stage s's pair partner computes under expert parallel (0: no pair, no EP).
inline int ep_far_count(const NcPlacement& p, const NcCosts& c, int s, int n) {
    const int fs = c.ep ? pair_partner(p, s) : -1;
    return fs < 0 ? 0 : (int) std::lround(p.stages[(size_t) fs].ep_frac * n);
}

// ---- the routed experts as a cache (QFN's --expert-cache auto: the expert VRAM is what the card has left, the rest
// served from RAM): a card's trunk MoE blocks' experts are cache_slots slots of the largest expert (nc_experts.cpp's
// Pool: 256 B aligned); the MTP block's stay fixed weights (nc_model.cpp keeps them on its card). The floor (one
// eighth of the card's experts) and the stream stage's cap (a read's non-resident experts streamed a layer, past
// it the CPU lane; two stage buffers + their tables, a pinned ring of kStreamPinSlots) are this family's own
// numbers - QFN sizes its cache from what is left but has no floor; invented, to be measured on the cards.
constexpr int kStreamCap = 64;
constexpr int kStreamPinSlots = 8;
constexpr int kCacheFloorDiv = 8;

inline constexpr int kExpertChunk = 32;   // VRAM slots an allocation (give-way returns whole chunks)
// recorded steps kept, and a card's share of one: 3 to 5 MiB each measured on 4 T4 (they grow with the launches)
inline constexpr size_t kStepRecs = 24;
inline constexpr uint64_t kStepRecBytes = 5ull << 20;

// a slot as the plan books it: its bytes + its share of what its chunk's allocation rounds up
inline uint64_t slot_booked(uint64_t slot_bytes) {
    constexpr uint64_t page = 2ull << 20;   // (an allocation takes whole pages; a small one is booked as one)
    const uint64_t chunk = slot_bytes * (uint64_t) kExpertChunk;
    return slot_bytes + ((page - chunk % page) % page + kExpertChunk - 1) / kExpertChunk;
}

// SAGUARO_NC_EXPERT_TIER=1: the experts no card holds in runtime/experts' RAM store and read cache instead of this
// family's own copies. Off until a card run has measured it.
inline bool expert_tier_on() {
    const char* e = std::getenv("SAGUARO_NC_EXPERT_TIER");
    return e && std::atoi(e) != 0;
}

// the lane's worker threads: half the host's (the other half is the mixer's and the rest of the box's);
// NEMOCHONK_LANE_THREADS (test / A-B knob, read once) names the count directly
inline int lane_threads() {
    static const int n = [] {
        if (const char* e = std::getenv("NEMOCHONK_LANE_THREADS")) {
            const int v = std::atoi(e);
            if (v >= 1) return v;
        }
        return std::max(1, (int) std::thread::hardware_concurrency() / 2);
    }();
    return n;
}

// The read cache's experts: each lane worker and a read's copy thread hold one at a time, of two layers at most (the
// overlapped lane of one step and the next's), and the serve thread one on its way into a card's slot (NcExperts::put).
inline int expert_file_slots() { return 2 * (lane_threads() + 1) + 1; }
constexpr long kExpertSlotWaitMs = 250;   // past it an expert comes from the mapping: the same bytes, no stalled step
constexpr uint64_t kExpertAlign = 64;   // an expert's down rows in the RAM store

struct NcStageCache {
    uint64_t slot_bytes = 0;     // one slot
    int64_t slots = 0;           // every cacheable expert of the stage's blocks
    uint64_t experts = 0;        // their bytes (out of the stage's fixed weights)
    uint64_t stream = 0, stream_slack = 0, pin = 0;
    uint64_t stream_fixed = 0, stream_expert = 0;   // the stage by width: fixed + W x expert (both turns, rounding)
    int width = 0;                                  // the widest stage (min(kStreamCap, max_n))
    int max_n = 0;               // the widest layer's experts (the stage tables)
};

inline NcStageCache stage_cache(const NcPlacement& p, const NcCosts& c, int s) {
    NcStageCache k;
    for (const NcBlockCost& b : c.blocks) {
        if (b.mtp || b.n_experts <= 0 || p.stage_of_block(b.block) != s) continue;
        k.slot_bytes = std::max(k.slot_bytes, b.expert_bytes);
        k.slots += b.n_experts;
        k.experts += b.experts;
        k.max_n = std::max(k.max_n, b.n_experts);
    }
    const int fs = c.ep ? pair_partner(p, s) : -1;
    if (fs >= 0)   // (expert parallel: part of its own layers' experts on the partner, part of the partner's here)
        for (const NcBlockCost& b : c.blocks) {
            if (b.mtp || b.n_experts <= 0) continue;
            const int sb = p.stage_of_block(b.block);
            if (sb == s) k.slots -= ep_far_count(p, c, s, b.n_experts);
            if (sb != fs) continue;
            k.slot_bytes = std::max(k.slot_bytes, b.expert_bytes);
            k.slots += ep_far_count(p, c, fs, b.n_experts);
            k.max_n = std::max(k.max_n, b.n_experts);
        }
    if (!k.slots) return k;
    k.slot_bytes = (k.slot_bytes + 255) & ~(uint64_t) 255;
    // (a step streams at most kStreamCap distinct misses of one layer, and never more than its experts)
    const uint64_t stage = (uint64_t) std::min(kStreamCap, k.max_n) * k.slot_bytes, tab = 2ull * (uint64_t) k.max_n * sizeof(void*);
    k.stream = 2 * (stage + tab);
    k.stream_slack = 2 * (upload_slack(stage) + upload_slack(tab));
    k.pin = (uint64_t) kStreamPinSlots * k.slot_bytes;
    k.width = std::min(kStreamCap, k.max_n);
    k.stream_expert = k.slot_bytes;                     // (one turn's; the stage has two: stream_in's ss.turn)
    k.stream_fixed = 2 * (tab + upload_slack(tab));
    return k;
}

// The card's buffers bind() allocates beside the scratch carve, at the factory's row cap max_T (NcModel's
// max(max_chunk, max_rows x max_width)): the card's one set of MoE activation buffers (moe_act.hpp, one
// allocation each, every buffer the largest of the card's MoE layers': nc_ops_gpu.cu ActArena) and, on a card holding an attention block,
// the int8 MQA's gather workspace (nc_ops_gpu.cu mqa_i8: kernels/mqa.hpp ws_layout at its largest shape - a 64-row
// tile, every one of the indexer's top-k picks - plus the rows' pick counts), reserved at bind (ops::mqa_reserve):
// only its rounding here.
// kernel_scratch: the kernel library's own grow-only scratch on the card at max_T (mm.cu's q8 / round scratch,
// moe_gpu.cu's quant scratch, gdp_chunk.cu's workspace), with its rounding - reported apart as
// DevicePlace::scratch_bytes (G1); 0 until the kernels report their sizes (saguaro/q1-nc-speed fills it).
struct NcStageBuffers {
    uint64_t moe_act = 0, slack = 0, kernel_scratch = 0;
    uint64_t total() const { return moe_act; }
};

inline uint64_t mqa_ws_bytes(const loader::Geometry& g, int splits) {
    return mqa::ws_layout(64, (int) g.n_heads, (int) g.head_dim, (int) g.idx_topk, std::max(1, splits)).bytes;
}

inline NcStageBuffers stage_buffers(const NcPlacement& p, const NcCosts& c, const loader::Geometry& g, int s,
                                    size_t max_T, int mqa_splits) {
    NcStageBuffers b;
    bool attn = false;
    size_t act[moe::ActSizes::kBuffers] = {};   // one set a card: each buffer the largest of its layers' (ActArena)
    for (const NcBlockCost& bc : c.blocks) {
        if (p.stage_of_block(bc.mtp ? p.n_trunk : bc.block) != s) continue;
        attn |= bc.mixer != 'g';
        if (bc.n_experts <= 0 || bc.moe_ffn == 0) continue;
        const moe::ActSizes A = moe::act_sizes((size_t) g.dim, (size_t) g.n_experts, (size_t) g.topk,
                                               (size_t) g.latent, (size_t) bc.moe_ffn, max_T);
        for (int i = 0; i < moe::ActSizes::kBuffers; ++i) act[i] = std::max(act[i], A.at(i));
    }
    for (int i = 0; i < moe::ActSizes::kBuffers; ++i)
        if (act[i]) b.moe_act += act[i], b.slack += upload_slack(act[i]);
    if (attn && g.idx_topk > 0) {   // (the workspace itself is in the kernels' scratch, stage_kernel_scratch: one buffer)
        const uint64_t ws = mqa_ws_bytes(g, mqa_splits), np = (uint64_t) max_T * sizeof(int);
        b.slack += upload_slack(ws) + upload_slack(np);
    }
    return b;
}

inline std::string to_string(const NcPlacement& p) {
    std::string s = std::string("nemochonk placement ") + layout_name(p.layout) + " (" + p.row + "):";
    for (size_t i = 0; i < p.stages.size(); ++i) {
        const NcStage& st = p.stages[i];
        s += " [card " + std::to_string(st.dev);
        if (st.tp > 1) {
            s += " + TP" + std::to_string(st.tp) + " {";
            for (size_t r = 0; r < st.members.size(); ++r)
                s += (r ? "," : "") + std::to_string(st.members[r]);
            s += "} " + std::string(ex::comm_name(st.within));
        }
        s += " blocks " + std::to_string(st.b0) + "-" + std::to_string(st.b1);
        if (i + 1 < p.stages.size()) s += " -> " + std::string(ex::comm_name(st.handoff));
        s += "]";
    }
    s += " lane:";
    for (const NcLaneNode& ln : p.lane) {
        s += " node" + std::to_string(ln.node) + "x" + std::to_string(ln.threads) + "{";
        for (size_t i = 0; i < ln.stages.size(); ++i) s += (i ? "," : "") + std::to_string(ln.stages[i]);
        s += "}";
    }
    return s;
}

}  // namespace nemochonk::model
