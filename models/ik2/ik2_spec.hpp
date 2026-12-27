// models/ik2/ik2_spec.hpp - the Inkling 2 family's declaration (docs/design/IK2-ON-HOST.md): geometry and sizes from the
// GGUF's headers, the conversation's parts, the placement on one card or as tensor parallel over a pair. No device.
//
// Per member m (a card), in this order:
//   kv_global@m  per cell: the full-attention visits' K and V, runs [visit i][K, V], a row (KV / tp) x D values
//   kv_ring@m    fixed: the sliding visits' rings, [visit i][K, V][window + chunk rows]
//   conv_hist@m  fixed: every visit's short-conv histories, floats [3][KVD] k, [3][KVD] v, [3][C] attn, [3][C] mlp
// conv_hist is recurrent: a conversation continues only at its own length or at a checkpoint.
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include "../../src/ik2/ik2_config.hpp"
#include "saguaro/artifact/gguf_source.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace saguaro::model::ik2 {

inline constexpr const char* kFamily = "ik2";
inline constexpr int kChunk = 2048;          // the engine's --chunk default
inline constexpr int kPartsPerMember = 3;    // kv_global, kv_ring, conv_hist
inline constexpr uint64_t kRamHeadroom = 2ull << 30;   // the RAM left to the system beside the experts
inline constexpr uint64_t kReserve = 3ull << 29;   // the room the engine keeps beside weights at load (ik2_main.cu)

struct Geometry {
    ::ik2::metal::Ik2Config c;
    std::string architecture, name;
    int64_t trained_context = 0;
    uint64_t dense_bytes = 0, expert_bytes = 0;
    uint64_t expert_max = 0;                 // the largest expert (gate, up and down)
    std::vector<uint64_t> layer_expert;      // [n_layer]: one expert of the layer
    std::string dense_quant, expert_quant;
    std::vector<int> visit_layer;            // [n_visit]: the layer a visit runs
    int n_full = 0, n_slide = 0;             // the visits by kind

    bool sliding(int visit) const { return c.sliding[(size_t) visit_layer[(size_t) visit]] != 0; }
};

// A tensor's bytes; the shared reader has no NVFP4 geometry (64 values in 36 bytes, ik2_kernels.cu's block_bytes).
inline uint64_t tensor_bytes(const artifact::TensorRef& t) {
    if (t.bytes || t.type != 40) return t.bytes;
    uint64_t n = 1;
    for (uint64_t d : t.shape) n *= d;
    return n / 64 * 36;
}

inline bool read_geometry(const std::string& pack, Geometry& g, std::string& err) {
    char magic[6] = {};
    if (std::ifstream(pack, std::ios::binary).read(magic, 6) && !std::memcmp(magic, "STRATA", 6)) {
        err = pack + " is a Strata pack: the host path reads Inkling 2 from a GGUF so far";
        return false;
    }
    ::ik2::metal::ModelFile f;               // (its metadata; the tensors over every shard below)
    if (!f.open(pack, err)) return false;
    if (!::ik2::metal::parse_config(f, g.c, err)) return false;
    auto src = artifact::GgufSource::create(pack, err);
    if (!src) return false;
    uint64_t dense_max = 0, exp_max = 0;
    std::vector<uint64_t> layer((size_t) g.c.n_layer, 0);
    for (const artifact::TensorRef& t : src->tensors()) {
        const uint64_t b = tensor_bytes(t);
        if (!b) {
            err = "tensor " + t.name + " has type " + t.type_name + ", which this family does not size";
            return false;
        }
        if (t.name == "token_embd.weight") continue;   // (host memory)
        const bool ex = t.name.find("_exps.weight") != std::string::npos;
        (ex ? g.expert_bytes : g.dense_bytes) += b;
        if (ex)
            if (const int l = std::atoi(t.name.c_str() + 4); l >= 0 && l < g.c.n_layer) layer[(size_t) l] += b;   // blk.<l>.
        if (b > (ex ? exp_max : dense_max)) (ex ? exp_max : dense_max) = b, (ex ? g.expert_quant : g.dense_quant) = t.type_name;
        if (t.name == "output.weight" && !t.shape.empty()) {
            uint64_t n = 1;
            for (uint64_t d : t.shape) n *= d;
            g.c.n_rows = (int) (n / (uint64_t) g.c.C);
        }
    }
    if (!g.expert_bytes || g.c.n_rows < g.c.n_vocab) {
        err = pack + " has no routed experts or no output head of its vocabulary";
        return false;
    }
    g.layer_expert.clear();
    for (uint64_t b : layer) g.layer_expert.push_back(b / (uint64_t) g.c.E);
    g.expert_max = *std::max_element(g.layer_expert.begin(), g.layer_expert.end());
    const auto* a = f.get("general.architecture");
    g.architecture = a->str;
    const auto* nm = f.get("general.name");
    g.name = nm && !nm->str.empty() ? nm->str : std::filesystem::path(pack).stem().string();
    const auto* ct = f.get(g.architecture + ".context_length");
    g.trained_context = ct ? (int64_t) ct->num : 262144;
    const int n_core = g.c.core1 - g.c.core0;
    for (int v = 0; v < g.c.n_visit; ++v) {
        int l = v;
        if (g.c.n_pass > 1 && v >= g.c.core0)
            l = v < g.c.core0 + g.c.n_pass * n_core ? g.c.core0 + (v - g.c.core0) % n_core : v - (g.c.n_pass - 1) * n_core;
        g.visit_layer.push_back(l);
        (g.c.sliding[(size_t) l] ? g.n_slide : g.n_full) += 1;
    }
    return true;
}

// The K/V's bytes a value as the engine reads SAGUARO_IK2_KV (0: a format the host does not hold yet).
inline int kv_value_bytes() {
    const char* e = std::getenv("SAGUARO_IK2_KV");
    const std::string s = e ? e : "f16";
    return s == "fp8" || s == "e4m3" ? 1 : s == "f16" || s == "fp16" || s.empty() ? 2 : 0;
}

inline int64_t context_of(const ModelConfig& cfg, const Geometry& g) {
    return cfg.max_context > 0 ? cfg.max_context : g.trained_context;
}
inline int64_t ring_rows(const Geometry& g, int64_t ctx) {
    return std::min<int64_t>(ctx, g.c.window + kChunk);
}

// The cards: one, or a pair as tensor parallel. Empty `why`: `tp` is the width.
inline std::string layout_of(const ModelConfig& cfg, const Geometry& g, int& tp) {
    const int n = std::max<int>(1, (int) cfg.devices.size());
    const std::string l = cfg.layout.empty() || cfg.layout == "exec" ? (n == 2 ? "tp2" : "single") : cfg.layout;
    tp = l == "tp2" ? 2 : 1;
    if (l != "single" && l != "tp2") return "no Inkling 2 layout '" + l + "' on the host (single, tp2)";
    if (n != tp) return "layout " + l + " takes " + std::to_string(tp) + " card(s), " + std::to_string(n) + " named";
    for (int i = 0; i < (int) cfg.devices.size(); ++i)
        if (cfg.devices[(size_t) i] != i) return "the engine numbers its cards from 0: choose cards with CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES";
    if (tp > 1 && (g.c.KV % tp || g.c.F % tp || (g.c.H / tp) * g.c.D % 128)) return "the heads or the experts' width do not divide by " + std::to_string(tp);
    if (kv_value_bytes() == 0) return "SAGUARO_IK2_KV must be f16 or fp8 on the host";
    return "";
}

// The VRAM one member allocates at load beside the weights: ik2_main.cu's "the work buffers" in its order, at the hosted
// chunk and with no layer-major pass (T_sup 0). Where a path takes less (the offload path's compact buffers), the larger.
inline uint64_t work_bytes(const Geometry& g, int64_t ctx, int tp, bool pascal = false) {
    const auto& c = g.c;
    const uint64_t T = kChunk, C = c.C, H = c.H / tp, KV = c.KV / tp, HD = H * c.D, KD = KV * c.D, F = c.F / tp, S = T * c.K, E = c.E;
    const uint64_t R = H * (uint64_t) c.d_rel, dense16 = (2 * HD + 2 * KD + R) * C;
    const uint64_t lg = std::max<uint64_t>(8 * H * (uint64_t) ctx + 8 * H * 128 * 130, 64ull << 20);
    uint64_t f = 7 * T * C + 3 * T * HD + 4 * T * KD + T * R + T * H + 8 * T * KV;      // the streams, the projections
    f += lg + (uint64_t) (c.n_layer / c.block + 1) * T * C;                             // the logits, the blocks' residuals
    f += 512 * H * (uint64_t) std::max(c.extent, c.extent_swa);                         // the relative bias
    f += std::max({2 * S * F, T * (2 * HD + 2 * KD + R + H + 8 * KV), (lg + 1) / 2});   // gu32
    f += S * C + 4 * S + T * E + 16ull * c.n_rows;                                      // y32, the picks' scales, the router, the head
    if (c.n_pass > 1) {                                                                 // the loop's banks, messages and gates
        const uint64_t core = (uint64_t) (c.core1 - c.core0), rank = (uint64_t) c.rank;
        f += T * C * (10 + core / (uint64_t) c.block) + 4 * core * C + 3 * T * (3 * rank + 2);
    }
    uint64_t h = T * (std::max(C, HD) + 5 * C) + 2 * F * C + S * F + dense16;           // FP16: inputs, limbs, h16, a layer's decode
    if (tp > 1) h += T * C + S * F;
    const uint64_t G = E + S / 8, rg = std::min<uint64_t>(96 * (uint64_t) c.K, T);      // the experts' groups
    uint64_t b = 4 * f + 2 * h + 4 * (5 * S + 2 * T) + 8 * S + 76 * G + 76 * (E + rg / 8) + 16 * rg;
    b += 4 * 8192 + 4 * (2 + 2 * 4096) + 4 * (((uint64_t) c.n_vocab + 8191) / 8192 * 1024);   // the packs, a token's candidates
    if (kv_value_bytes() == 1) b += 4 * (uint64_t) std::min<int64_t>(ctx, 32768) * KD;  // FP8 rows unpacked for cuBLAS
    if (tp > 1) b += 2 * (uint64_t) (tp - 1) * T * C * 4;                               // the sums' receive slots
    if (pascal) b += 4 * (std::min<uint64_t>(dense16, 20000000) + T * C);               // its prompt products' F32 upcasts
    return b;
}

// The pinned host memory of a member's work buffers.
inline uint64_t pinned_bytes(const Geometry& g) {
    const auto& c = g.c;
    const uint64_t T = kChunk, S = T * c.K, rg = std::min<uint64_t>(96 * (uint64_t) c.K, T);
    return 56 * S + 8 * T + (T + 8) * c.C * 4 + 4ull * c.n_rows + 4 * 8192 + 4 * (2 + 2 * 4096) + 76 * ((uint64_t) c.E + rg / 8) + 16 * rg;
}

// What a card short of its experts holds beside its cache: the fetch stage (an expert a pick, for every slot size: the
// looped core's and a larger one of the other layers, else each size there is), the cache's tables, and the room the
// engine leaves free on this path (SAGUARO_IK2_ROOM_MB).
inline uint64_t offload_bytes(const Geometry& g) {
    const auto& c = g.c;
    const auto env = [](const char* n, double d) { const char* e = std::getenv(n); return e ? std::atof(e) : d; };
    std::vector<uint64_t> sizes = g.layer_expert;
    if (c.n_pass > 1 && c.core1 > c.core0) {
        const uint64_t core = *std::max_element(sizes.begin() + c.core0, sizes.begin() + std::min(c.core1, c.n_layer));
        const uint64_t most = *std::max_element(sizes.begin(), sizes.end());
        sizes = {core};
        if (most > core) sizes.push_back(most);
    }
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    const uint64_t n = (uint64_t) std::max<int64_t>(c.K, (int64_t) env("SAGUARO_IK2_STAGE", c.K));
    uint64_t b = (uint64_t) std::max(0.0, env("SAGUARO_IK2_ROOM_MB", 1024.0)) << 20;
    for (uint64_t s : sizes) b += n * (s + 8) + (2ull << 20);
    return b + 32 * (uint64_t) (c.n_layer * c.E);
}

// The VRAM card `dev` keeps for the host's own allocations: `rows` conversations' state at the full context, the room its
// growth copies through, the logits and the host's margin (host_plan.hpp card_demand's terms).
inline uint64_t host_keep(const ModelSpec& s, int dev, int64_t ctx, int rows) {
    const uint64_t R = (uint64_t) std::max(1, rows);
    uint64_t b = (R + 1) * (uint64_t) s.info.vocab * 4 + (256ull << 20), grow = 0;
    for (const StatePart& p : s.state) {
        if (p.dev != dev) continue;
        const uint64_t full = p.fixed_bytes + p.bytes_per_cell * (uint64_t) ctx;
        b += R * (full + (2ull << 20));
        if (p.bytes_per_cell) grow = std::max(grow, (full + 1) / 2);
    }
    return b + grow;
}

inline ModelSpec empty_spec() {
    ModelSpec s;
    s.info.family = kFamily;
    s.info.architecture = "inkling2";
    return s;
}

inline ModelSpec describe(const Geometry& g, const ModelConfig& cfg) {
    const auto& c = g.c;
    ModelSpec s = empty_spec();
    s.info.architecture = g.architecture;
    s.info.name = g.name;
    s.info.trained_context = g.trained_context;
    s.info.vocab = c.n_vocab;
    s.info.layers = c.n_layer;
    // What the host path does today; the engine's own modes not here yet are in docs/design/IK2-ON-HOST.md.
    s.caps.layer_pause = false;
    s.caps.parallel = {ParallelMode::tp};
    s.det = DeterminismClass::E1;
    for (const config::FamilyAnswerReserve& row : config::kAnswerReserve)
        if (row.family == std::string_view(kFamily)) s.answer_reserve = row.cells;
    s.must.push_back({"dense", g.dense_bytes, g.dense_quant, LayerRange{0, c.n_layer}});
    s.experts.push_back({LayerRange{0, c.n_layer}, c.n_layer * c.E, g.expert_bytes / (uint64_t) (c.n_layer * c.E), g.expert_quant, 0});

    int tp = 1;
    const std::string why = layout_of(cfg, g, tp);
    const int64_t ctx = context_of(cfg, g);
    const uint64_t KD = (uint64_t) (c.KV / tp) * c.D, el = (uint64_t) std::max(1, kv_value_bytes());
    bool pascal = cfg.topology.devices.empty();   // (the host does not name a card's capability yet: then it counts as one)
    for (const auto& f : cfg.topology.devices) pascal = pascal || f.cc_major < 7;
    Placement p;
    p.layout = !why.empty() ? "none" : tp > 1 ? "tp2" : "single";
    if (!why.empty()) p.notes.push_back("ik2: " + why);
    for (int m = 0; m < tp; ++m) {
        const std::string at = "@" + std::to_string(m);
        auto part = [&](const char* name, uint64_t cell, uint64_t fixed, int blocks) {
            StatePart q;
            q.name = name + at;
            q.tiers = Tier::vram;
            q.bytes_per_cell = cell;
            q.fixed_bytes = fixed;
            q.blocks = blocks;
            q.layers = LayerRange{0, c.n_layer};
            q.dev = m;
            s.state.push_back(q);
        };
        part("kv_global", 2 * (uint64_t) g.n_full * KD * el, 0, 2 * g.n_full);
        part("kv_ring", 0, 2 * (uint64_t) g.n_slide * (uint64_t) ring_rows(g, ctx) * KD * el, 1);
        part("conv_hist", 0, (uint64_t) c.n_visit * 3 * (2 * KD + 2 * (uint64_t) c.C) * 4, 1);
        if (!why.empty()) continue;
        DevicePlace d;
        d.dev = m;
        d.role = tp > 1 ? "tp " + std::to_string(m) + "/" + std::to_string(tp) : "whole model";
        d.layers = LayerRange{0, c.n_layer};
        d.weight_bytes = g.dense_bytes + (tp > 1 ? g.expert_bytes / (uint64_t) tp : 0);   // (the dense counted whole)
        if (tp == 1) {   // one card: the experts as a cache, all of them where they fit
            d.cache_slot_bytes = (g.expert_max + 255) / 256 * 256;
            d.cache_slots = (int64_t) c.n_layer * c.E;
            d.cache_min_slots = c.E;
            d.cache_stream_bytes = offload_bytes(g);
        }
        d.scratch_bytes = 256ull << 20;                                    // cuBLAS, the kernels' code, a token's graph
        d.work_bytes = std::max(work_bytes(g, ctx, tp, pascal), kReserve - d.scratch_bytes);
        // (a card that cannot hold them all reads the others from RAM, and the RAM then holds every one)
        for (const auto& f : cfg.topology.devices)
            if (tp == 1 && f.id == 0 && f.vram_bytes && f.vram_bytes < g.dense_bytes + g.expert_bytes + d.work_bytes +
                                                                        d.scratch_bytes + host_keep(s, 0, ctx, cfg.parallel))
                d.host_bytes = g.expert_bytes + (uint64_t) (c.n_layer * c.E) * 4096;   // (each in whole pages)
        p.devices.push_back(d);
    }
    if (why.empty()) p.logits_dev = 0;
    s.placement = p;
    for (DevicePlace& d : s.placement->devices) d.host_bytes += pinned_bytes(g);
    return s;
}

inline ModelSpec describe_config(const ModelConfig& cfg) {
    Geometry g;
    std::string err;
    try {
        if (!read_geometry(cfg.pack, g, err)) return empty_spec();
    } catch (const std::exception&) {
        return empty_spec();
    }
    return describe(g, cfg);
}

}  // namespace saguaro::model::ik2
