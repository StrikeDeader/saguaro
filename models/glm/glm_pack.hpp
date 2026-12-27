// models/glm/glm_pack.hpp - a GLM pack sized for the model host's plan, before anything is loaded: the pack folder
// (index.txt's dense rows, native_experts.txt's experts, the GGUF shards beside it) read by the engine's own rules
// (saguaro/core/glm_pack_index.hpp), the layers shared out over the cards, and each card's share of the model and of a
// conversation. Host code, no device.
#pragma once

#include "glm/glm_spec.hpp"

#include "saguaro/core/glm_pack_index.hpp"
#include "saguaro/core/glm_host_rules.hpp"
#include "saguaro/core/glm_split_devices.hpp"
#include "saguaro/platform/host_ram.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace saguaro::model::glm {

struct Pack {
    std::string dir;                     // the pack folder (what the engine loads)
    Geometry geometry;
    std::vector<uint64_t> dense;         // per trunk layer: its dense weights on a card
    uint64_t common = 0, head = 0;       // ... the rows every card holds, the last card's
    std::vector<uint64_t> stride;        // per trunk layer: an expert's slot (0: a dense layer)
};

// The pack folder for what the config names: the folder itself, or a GGUF with its pack/ beside it.
inline std::string pack_dir_of(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_directory(path, ec)) {
        if (!fs::exists(fs::path(path) / "native_experts.txt", ec) &&
            fs::exists(fs::path(path) / "pack" / "native_experts.txt", ec))
            return (fs::path(path) / "pack").string();
        return path;
    }
    return (fs::path(path).parent_path() / "pack").string();
}

inline int type_bytes(uint32_t type) {
    int elems = 0, bytes = 0;
    return maya::block_geometry(type, elems, bytes) ? bytes : 0;
}

// False + err: not a pack this family serves on the host.
inline bool read_pack(const std::string& path, Pack& p, std::string& err) {
    namespace fs = std::filesystem;
    p = Pack{};
    p.dir = pack_dir_of(path);
    std::error_code ec;
    if (!fs::exists(fs::path(p.dir) / "native_experts.txt", ec)) {
        err = "glm: " + path + " has no pack folder (native_experts.txt): run the setup, or tools/iq_pack.py";
        return false;
    }
    if (fs::exists(fs::path(p.dir) / "exl3.txt", ec)) {
        err = "glm: " + p.dir + " is an EXL3 pack; the model host serves GGUF packs of this model only";
        return false;
    }
    std::vector<std::string> names;
    if (!maya::core::pack_shard_names(p.dir, names, err)) return false;
    try {
        std::vector<std::unique_ptr<maya::GgufFile>> files;
        for (const std::string& n : names) files.push_back(std::make_unique<maya::GgufFile>(p.dir + "/../" + n));
        Geometry& g = p.geometry;
        if (!fill_geometry(files[0]->metadata(), files[0]->tensors(), g, err)) return false;
        std::string stem = names[0].substr(0, names[0].find(".gguf"));
        if (const size_t of = stem.find("-of-"); of != std::string::npos) stem.resize(stem.rfind('-', of - 1));
        g.name = stem;
        const char* q8 = std::getenv("SAGUARO_GLM_KV_INT8");   // (load_pack's rule for the latent rows)
        g.kv_q8 = q8 != nullptr && std::atoi(q8) != 0 && g.kv_lora % 32 == 0;
        const auto find = [&](const std::string& n) -> const maya::TensorInfo* {
            for (const auto& f : files)
                if (const maya::TensorInfo* t = f->find(n)) return t;
            return nullptr;
        };
        const auto weight_bytes = [](int type, int n_in, int n_out) -> uint64_t {
            int elems = 0, bytes = 0;
            if (!maya::block_geometry((uint32_t) type, elems, bytes) || n_in % elems != 0)
                throw std::runtime_error("a dense row's type " + std::to_string(type) + " is not one the engine serves");
            return (uint64_t) (n_in / elems) * (uint64_t) bytes * (uint64_t) n_out;
        };
        p.dense.assign((size_t) g.layers, 0);
        p.stride.assign((size_t) g.layers, 0);
        std::ifstream ix(p.dir + "/index.txt");
        if (!ix) {
            err = "glm: cannot open " + p.dir + "/index.txt";
            return false;
        }
        std::string line;
        while (std::getline(ix, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            std::string nm, served, kind;
            ss >> nm >> served >> kind;
            const maya::TensorInfo* t = find(nm);
            if (t == nullptr) continue;
            const uint64_t b = maya::core::glm_pack_row_vram(nm, kind, t, true, weight_bytes);
            if (nm.rfind("blk.", 0) == 0) {
                const int il = std::atoi(nm.c_str() + 4);
                if (il >= 0 && il < g.layers) p.dense[(size_t) il] += b;
            } else if (nm == "output.weight" || nm == "output_norm.weight") {
                p.head += b;
            } else {
                p.common += b;
            }
        }
        std::ifstream ne(p.dir + "/native_experts.txt");
        while (std::getline(ne, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            long long il = -1, gu = 0, dt = 0, off = 0, b = 0;
            if (!(ss >> il >> gu >> dt >> off >> b) || il < 0 || il >= g.layers || b <= 0) continue;
            p.stride[(size_t) il] = maya::core::expert_stride((size_t) b, (size_t) type_bytes((uint32_t) gu),
                                                              (size_t) type_bytes((uint32_t) dt));
            g.expert_bytes = std::max<int64_t>(g.expert_bytes, b);
            if (g.expert_quant.empty()) g.expert_quant = maya::ggml_type_name((uint32_t) gu);
        }
        for (int il = g.dense_layers; il < g.layers; ++il)
            if (p.stride[(size_t) il] == 0) {
                err = "glm: " + p.dir + "/native_experts.txt has no experts for layer " + std::to_string(il);
                return false;
            }
        uint64_t dense = 0;
        for (uint64_t b : p.dense) dense += b;
        g.weights_bytes_per_layer = (int64_t) (dense / (uint64_t) g.layers);
    } catch (const std::exception& e) {
        err = "glm: " + p.dir + ": " + e.what();
        return false;
    }
    return true;
}

// ---- the cards ------------------------------------------------------------------------------------------------

// What a card holds beside its layers, measured on the live engine's load lines (4 T4, 1M context, 2026-12): the
// context, the prompt path and the route state 0.34-0.51 GB ("other"), and what kernels allocate on first use, which the
// engine keeps 700 MiB free for (of it the host's own kCardMarginBytes is 256).
inline constexpr uint64_t kCardOther = 512ull << 20, kCardLate = maya::core::kHostLateBytes;
inline constexpr int kScratchSlots = 8;     // the misses' scratch, whole experts (glm_fast_path.cu: 8 x sstride)
inline constexpr int kFloorSlots = 3 + 2;   // the slots a layer keeps past a route's experts (gf::kSpares + 2)
inline constexpr int kIndexRing = 8192 + 64;   // the indexer rings' positions (load_pack's ik_ring_)
inline constexpr int kStepRows = 8;            // the rows one batched step takes (Glm5Model::rows_max)
inline constexpr uint64_t kStepRowsWork = 32ull << 20;   // ... their activations on a card (rows_alloc: ~1 MB a row, and slack)
inline constexpr uint64_t kStateMark = 64;     // Glm5Model::kHostMarkBytes

struct Card {
    int dev = 0, l0 = 0, l1 = 0;
    int moe = 0, dsa = 0;               // its layers with experts, its DSA layers (a run each in the per-cell parts)
    uint64_t weights = 0, work = 0, slot = 0, fixed = 0;
    uint64_t ram = 0;                   // its share of the experts' copy in RAM
    uint64_t pinned = 0;                // the prompt path's own pinned RAM
    int part_kv = -1, part_index = -1, part_rings = -1;   // its parts in ModelSpec::state
};

// The fixed part of a conversation on layers [l0, l1) (Glm5Model::host_part): the residual pair, each KDA layer's state
// and conv history, each DSA layer's two indexer rings, the position mark.
inline uint64_t fixed_bytes(const Geometry& g, int l0, int l1, int64_t ctx) {
    const int64_t ring = std::min<int64_t>(ctx, kIndexRing);
    int64_t floats = (int64_t) 2 * g.hc * g.n_embd;
    for (int il = l0; il < l1; ++il)
        floats += g.head_kv[(size_t) il] == 0
                      ? (int64_t) g.d_inner() * g.kda_head_dim + (int64_t) 3 * g.d_inner() * (g.d_conv - 1)
                      : (int64_t) 2 * g.idx_key * ring;
    return (uint64_t) floats * 4 + kStateMark;
}

// The route state of a batched step's grouped experts on a card (Glm5Model::win_alloc, 16 tokens, 32 pipelined slots).
inline uint64_t group_window_bytes(const Geometry& g, int l0, int l1) {
    maya::core::GlmWindowShape w;
    w.T = 16;
    w.TS = 32;
    w.n_embd = (size_t) g.n_embd;
    w.d_inner = (size_t) g.d_inner();
    w.hc = (size_t) g.hc;
    w.n_ff = (size_t) g.n_ff_exp * (size_t) std::max(1, g.n_shared);
    w.n_ff_exp = (size_t) g.n_ff_exp;
    w.n_ff_dense = (size_t) g.n_ff_dense;
    w.q_lora = (size_t) g.q_lora;
    w.kv_lora = (size_t) g.kv_lora;
    w.idx_key = (size_t) g.idx_key;
    w.idx_heads = (size_t) g.idx_heads;
    w.n_head = (size_t) g.n_head;
    w.qk_nope = (size_t) g.qk_nope;
    w.v_head = (size_t) g.v_head;
    w.kda_head_dim = (size_t) g.kda_head_dim;
    w.n_expert = (size_t) g.n_experts;
    w.n_sel_max = (size_t) (g.idx_top_k + (g.idx_select_tail ? g.idx_kpool - 1 : 0));
    w.vocab = (size_t) g.vocab;
    for (int il = l0; il < l1; ++il) w.n_kda += g.head_kv[(size_t) il] == 0;
    w.head = l1 == g.layers;
    return maya::core::glm_window_bytes(w);
}

// The longest prompt chunk the engine may set up (prefill_setup): the configured one, else 32768 on one card, 8192 over several.
inline int64_t prompt_chunk(size_t cards) {
    const char* v = std::getenv("SAGUARO_GLM_PREFILL_CHUNK");
    if (v == nullptr || v[0] == '\0') v = std::getenv("SAGUARO_GLM_PREFILL");
    if (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0) return std::max(0LL, std::atoll(v));
    return cards == 1 ? 32768 : 8192;
}

// Each card's pinned RAM for reading prompts.
inline void book_prompt_ram(const Geometry& g, std::vector<Card>& cards, uint64_t free_ram) {
    const char* land = std::getenv("SAGUARO_GLM_PREFILL_LAND");
    const int64_t T = prompt_chunk(cards.size());
    for (size_t i = 0; i < cards.size(); ++i)
        cards[i].pinned = T <= 0 ? 0 : maya::core::glm_prompt_pinned(T, g.n_embd, g.hc, i + 1 < cards.size(), cards[i].slot, free_ram,
                                                       land != nullptr ? std::max(12, std::atoi(land)) : 0);
}

// An engine switch that takes a path the host does not drive, as the engine reads it ("": none is set).  Three count
// as set whatever their value: the engine looks at their presence, "0" included.
inline std::string refused_switch() {
    const auto said = [](const char* k, const char* v) {
        return std::string(k) + "=" + v + " is not served on the model host yet; unset it";
    };
    if (const char* v = std::getenv("SAGUARO_GLM_SLOW")) return said("SAGUARO_GLM_SLOW", v);
    for (const char* k : {"SAGUARO_GLM_DFLASH", "SAGUARO_GLM_EXPERT_HELPER"})
        if (const char* v = std::getenv(k); v != nullptr && v[0] != '\0') return said(k, v);
    if (const char* v = std::getenv("SAGUARO_GLM_KV_RESIDENT"); v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0)
        return said("SAGUARO_GLM_KV_RESIDENT", v);
    if (const char* v = std::getenv("SAGUARO_GLM_SEQS"); v != nullptr && std::atoi(v) > 1) return said("SAGUARO_GLM_SEQS", v);
    return {};
}

inline int64_t context_of(const Geometry& g, int64_t max_context) {
    return max_context > 0 ? max_context : g.trained_context > 0 ? g.trained_context : 32768;
}

// The layers over cfg.devices: cfg.layout "K1,K2,.." the first layer of each later card (the engine's --layer-split);
// else shared out by the cards' memory. Returns why it cannot, or "".
inline std::string place(const ModelConfig& cfg, const Pack& p, std::vector<Card>& cards) {
    const Geometry& g = p.geometry;
    const std::vector<int> devs = cfg.devices.empty() ? std::vector<int>{0} : cfg.devices;
    const int n = (int) devs.size();
    if (n > 16 || n > g.layers) return std::to_string(n) + " cards for " + std::to_string(g.layers) + " layers";
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < i; ++j)
            if (devs[(size_t) i] == devs[(size_t) j]) return "card " + std::to_string(devs[(size_t) i]) + " is named twice";
    std::vector<int> bounds;
    if (!cfg.layout.empty() && cfg.layout != "exec" && cfg.layout != "auto") {
        std::istringstream ss(cfg.layout);
        std::string x;
        while (std::getline(ss, x, ',')) {
            if (x.empty() || x.find_first_not_of("0123456789") != std::string::npos)
                return "layout \"" + cfg.layout + "\" is not a list of layers (K1,K2,..: the first layer of each later card)";
            bounds.push_back(std::atoi(x.c_str()));
        }
        bool ok = (int) bounds.size() == n - 1;
        for (size_t i = 0; ok && i < bounds.size(); ++i)
            ok = bounds[i] >= 1 && bounds[i] < g.layers && (i == 0 || bounds[i] > bounds[i - 1]);
        if (!ok)
            return "layout \"" + cfg.layout + "\" needs " + std::to_string(n - 1) + " rising layers below " +
                   std::to_string(g.layers) + " for " + std::to_string(n) + " cards";
    } else if (n > 1) {
        std::vector<double> cost, cap;
        for (int il = 0; il < g.layers; ++il)
            cost.push_back((double) p.dense[(size_t) il] + (double) p.stride[(size_t) il] * g.n_experts);
        for (int i = 0; i < n; ++i) {
            double vram = 0;
            for (const exec::DeviceFact& f : cfg.topology.devices)
                if (f.id == devs[(size_t) i]) vram = (double) f.vram_bytes;
            cap.push_back(std::max(1.0e9, vram - 2.0e9));   // (glm_auto_bounds' figure)
        }
        bounds = maya::core::glm_proportional_bounds(cost, cap);
    }
    const int64_t ctx = context_of(g, cfg.max_context);
    cards.clear();
    for (int i = 0; i < n; ++i) {
        Card c;
        c.dev = devs[(size_t) i];
        c.l0 = i == 0 ? 0 : bounds[(size_t) i - 1];
        c.l1 = i + 1 < n ? bounds[(size_t) i] : g.layers;
        c.weights = p.common + (i + 1 == n ? p.head : 0);
        for (int il = c.l0; il < c.l1; ++il) {
            c.weights += p.dense[(size_t) il];
            c.moe += p.stride[(size_t) il] > 0;
            c.dsa += g.head_kv[(size_t) il] != 0;
            c.slot = std::max(c.slot, p.stride[(size_t) il]);
        }
        // the two activation arenas (rows of the widths below, the indexer's scores), and the misses' scratch
        c.work = kScratchSlots * c.slot + kCardOther + (uint64_t) (ctx / g.idx_kpool) * 8 + (uint64_t) g.vocab * 8 +
                 (16ull << 20);
        if (cfg.parallel > 1) {
            c.work += kStepRowsWork;
            const char* ge = std::getenv("SAGUARO_GLM_GROUP_EXPERTS");   // (each further row's own 8 miss slots)
            if (ge != nullptr && std::atoi(ge) != 0)
                c.work += (uint64_t) (std::min(cfg.parallel, kStepRows) - 1) * kScratchSlots * c.slot +
                          group_window_bytes(g, c.l0, c.l1);
        }
        c.fixed = fixed_bytes(g, c.l0, c.l1, ctx);
        cards.push_back(c);
    }
    return {};
}

// The experts' copy in RAM (the engine's RAM tier, pinned), bytes: SAGUARO_GLM_RAM_GB; else what is free now less the
// engine's headroom, the prompt path's own and one whole chat, which may be parked there. Never more than all experts. The free RAM leaves ZFS's
// cache out: on such a machine name the size.
inline uint64_t ram_tier_bytes(const Pack& p, const std::vector<Card>& cards, int64_t ctx, uint64_t free_ram) {
    const Geometry& g = p.geometry;
    uint64_t all = 0, chat = 0;
    for (uint64_t s : p.stride) all += s * (uint64_t) g.n_experts;
    for (const Card& c : cards) chat += c.pinned + c.fixed + (uint64_t) ctx * (uint64_t) c.dsa * (kv_row_bytes(g) + pool_row_bytes(g));
    if (const char* v = std::getenv("SAGUARO_GLM_RAM_GB"))
        return std::min(all, (uint64_t) (std::max(0.0, std::atof(v)) * 1073741824.0));
    double head = 6.0;
    if (const char* v = std::getenv("SAGUARO_GLM_RAM_HEADROOM_GB")) head = std::max(0.0, std::atof(v));
    const uint64_t keep = (uint64_t) (head * 1073741824.0) + chat;
    return std::min(all, free_ram > keep ? free_ram - keep : 0);
}

// The tier shared out over the cards by the experts each does not hold (`slots`: the slots it has; empty or -1: by all
// of its experts), the last card taking the rounding.
inline void share_ram_tier(const Pack& p, std::vector<Card>& cards, uint64_t tier, const std::vector<int64_t>& slots = {}) {
    std::vector<double> out(cards.size(), 0);
    double all = 0;
    for (size_t i = 0; i < cards.size(); ++i) {
        for (int il = cards[i].l0; il < cards[i].l1; ++il) out[i] += (double) p.stride[(size_t) il];
        const int64_t n = (int64_t) cards[i].moe * p.geometry.n_experts;
        if (i < slots.size() && slots[i] >= 0 && n > 0) out[i] *= (double) std::max<int64_t>(0, n - slots[i]) / (double) n;
        all += out[i];
    }
    uint64_t left = tier;
    for (size_t i = 0; i < cards.size(); ++i) {
        cards[i].ram = i + 1 == cards.size() || all <= 0 ? left : std::min(left, (uint64_t) ((double) tier * out[i] / all));
        left -= cards[i].ram;
    }
}

// A card's expert pool, bytes: at the load, and once every conversation is at its longest (what a pool that cannot
// shrink may have from the start).  A host that sized no cache: every expert only on a card known to hold them all
// beside the conversations, else the floor.
struct PoolBytes {
    uint64_t load = 0, full = 0;
};
inline PoolBytes pool_bytes(const ModelConfig& cfg, const Geometry& g, const Card& c, size_t i, const mem::PlanResult* plan) {
    const int64_t all = (int64_t) c.moe * g.n_experts;
    int64_t n = std::min<int64_t>(all, (int64_t) c.moe * (g.experts_per_token + kFloorSlots));
    if (i < cfg.cache_slots.size()) {
        n = cfg.cache_slots[i] < 0 ? all : std::min(cfg.cache_slots[i], all);
    } else {
        uint64_t vram = 0;
        for (const exec::DeviceFact& f : cfg.topology.devices)
            if (f.id == c.dev) vram = (uint64_t) f.vram_bytes;
        const uint64_t chat = c.fixed + (uint64_t) context_of(g, cfg.max_context) * (uint64_t) c.dsa * (kv_row_bytes(g) + pool_row_bytes(g));
        if (c.weights + c.work + kCardLate + (256ull << 20) + (uint64_t) std::max(1, cfg.parallel) * chat + (uint64_t) all * c.slot <= vram)
            n = all;
    }
    PoolBytes b{(uint64_t) n * c.slot, (uint64_t) n * c.slot};
    if (plan != nullptr && plan->valid && i < plan->devices.size() && c.slot > 0)
        b.full = std::min(b.load, plan->devices[i].expert_vram / c.slot * c.slot);
    return b;
}

// The spec the host serves from: describe()'s with each card's state parts, the per-card report, and only the
// abilities the family's Model has here (docs/design/GLM-ON-HOST.md lists the rest).
inline ModelSpec describe_placed(const Pack& p, std::vector<Card>& cards) {
    const Geometry& g = p.geometry;
    ModelSpec s = describe(g);
    s.caps.read_beside = s.caps.layer_pause = s.caps.images = s.caps.kv_host_tier = false;
    s.caps.drafts.clear();
    s.vision.reset();
    s.state.clear();
    const auto part = [&](const char* name, const Card& c, uint64_t per_cell, uint64_t fixed) {
        StatePart x;
        x.name = cards.size() == 1 ? name : std::string(name) + "." + std::to_string(&c - cards.data());
        x.tiers = Tier::vram;
        x.bytes_per_cell = per_cell;
        x.fixed_bytes = fixed;
        x.layers = LayerRange{c.l0, c.l1};
        x.dev = c.dev;
        x.blocks = per_cell > 0 ? c.dsa : 1;
        s.state.push_back(x);
        return (int) s.state.size() - 1;
    };
    Placement pl;
    pl.layout = cards.size() == 1 ? "single" : "layer-split";
    for (size_t i = 0; i < cards.size(); ++i) {
        Card& c = cards[i];
        if (c.dsa > 0) {
            c.part_kv = part("kv", c, (uint64_t) c.dsa * kv_row_bytes(g), 0);
            c.part_index = part("indexer", c, (uint64_t) c.dsa * pool_row_bytes(g), 0);
        }
        c.part_rings = part("rings", c, 0, c.fixed);
        DevicePlace d;
        d.dev = c.dev;
        d.role = "stage " + std::to_string(i) + " layers " + std::to_string(c.l0) + "-" + std::to_string(c.l1 - 1);
        d.layers = LayerRange{c.l0, c.l1};
        d.weight_bytes = c.weights;
        d.work_bytes = c.work;
        d.scratch_bytes = kCardLate;
        d.host_bytes = c.pinned;   // (the RAM tier: Placement::expert_ram_bytes)
        d.cache_slot_bytes = c.slot;
        d.cache_slots = (int64_t) c.moe * g.n_experts;
        d.cache_min_slots = (int64_t) c.moe * (g.experts_per_token + kFloorSlots);
        pl.devices.push_back(d);
    }
    pl.logits_dev = cards.back().dev;
    uint64_t ram = 0;
    for (const Card& c : cards) ram += c.ram;
    // (with every expert that is off the cards also the slots a miss lands in: 16 a size of expert, a card)
    pl.expert_ram_bytes = ram;
    uint64_t all = 0;
    for (uint64_t b : p.stride) all += b * (uint64_t) g.n_experts;
    if (ram >= all)
        for (const Card& c : cards) {
            std::set<uint64_t> sizes(p.stride.begin() + c.l0, p.stride.begin() + c.l1);
            for (uint64_t b : sizes) pl.expert_ram_bytes += 16 * b;
        }
    pl.expert_ram_pinned = true;
    pl.notes.push_back("the experts past the cards' slots: up to " + std::to_string(ram >> 30) + " GiB of them in RAM" +
                       (std::getenv("SAGUARO_GLM_RAM_GB") ? " (SAGUARO_GLM_RAM_GB)" : "") + ", the others from the pack's file");
    s.placement = pl;
    return s;
}

inline constexpr const char* kRamUnknownNote = "this system's free RAM is unknown: sized as if 4 GiB were free (SAGUARO_GLM_RAM_GB names the experts' share)";
static_assert(maya::platform::kUnknownHostRam == 4ull << 30);

// describe() for the registry (total: a pack that will not read declares the empty shape, and says why in the notes).
inline ModelSpec describe_config_on(const ModelConfig& cfg, const maya::platform::RamProbePaths& paths) {
    Pack p;
    std::vector<Card> cards;
    std::string why;
    if (read_pack(cfg.pack, p, why)) {
        if (why = place(cfg, p, cards); why.empty()) {
            const int64_t ctx = context_of(p.geometry, cfg.max_context);
            const maya::platform::HostRamFigure ram = maya::platform::host_ram_to_size_from(paths);
            book_prompt_ram(p.geometry, cards, ram.bytes);
            share_ram_tier(p, cards, ram_tier_bytes(p, cards, ctx, ram.bytes));
            ModelSpec s = describe_placed(p, cards);
            if (!ram.known) s.placement->notes.push_back(kRamUnknownNote);
            if (cfg.topology.devices.size() == cards.size())
                for (size_t i = 0; i < cards.size(); ++i) s.placement->devices[i].numa = cfg.topology.devices[i].numa_node;
            return s;
        }
        why = "glm: " + why;
    }
    ModelSpec s = describe(p.geometry);
    s.placement = Placement{};
    s.placement->layout = "none";
    s.placement->notes.push_back(why);
    return s;
}
inline ModelSpec describe_config(const ModelConfig& cfg) { return describe_config_on(cfg, {}); }

}  // namespace saguaro::model::glm
