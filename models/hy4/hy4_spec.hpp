// models/hy4/hy4_spec.hpp - the Hy4-Flash family's declaration: the pack read (a packed folder, or the GGUF's header),
// the conversation's parts, the experts and the one-card placement.  Pure: no device, no weights mapped.
#pragma once

#include "saguaro/artifact/gguf_reader.hpp"
#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include "hy4_pack.hpp"
#include "hy4_state.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace saguaro::model::hy4fam {

inline constexpr const char* kFamily = "hy4";
inline constexpr const char* kArch = "hy_v4_flash";

// The prompt chunk of this path (the engine's kChunkBase): the rings' slack is one chunk, since a checkpoint copies them
// whole.  Today's engine keeps 16384 positions for its rewinds.
inline constexpr int kChunk = 1024;

struct Geometry {
    ::hy4::Pack pack;        // the text files (or the GGUF header's same keys): nothing mapped
    bool folder = false;     // a packed folder: what bind() needs
    std::string name;
};

// The GGUF header as the pack's keys (tools/hy4/pack_gguf.py's geometry(), the same names).
inline bool read_gguf(const std::string& path, ::hy4::Pack& pk, std::string& err) {
    const maya::GgufFile f(path);
    const maya::MetaValue* arch = f.get("general.architecture");
    if (!arch || arch->s != kArch) {
        err = path + ": general.architecture is not " + kArch;
        return false;
    }
    const std::string pre = std::string(kArch) + ".";
    auto num = [&](const char* k, double d) {
        const maya::MetaValue* v = f.get(pre + k);
        return v && v->is_num() ? v->num() : d;
    };
    auto put = [&](const char* key, double v) {
        char b[40];
        std::snprintf(b, sizeof b, "%.17g", v);
        pk.kv[key] = b;
    };
    // a list a block: the key's array, or its one value for every block; `fill` past its end
    auto list = [&](const char* k, int n, double one, double fill, bool flag) {
        std::vector<double> v;
        maya::MetaValue m;
        if (f.get_full(pre + k, m) && !m.is_num())
            for (const maya::MetaValue& x : m.items) v.push_back(x.num());
        else v.assign((size_t) n, num(k, one));
        v.resize((size_t) n, fill);
        std::string s;
        for (size_t i = 0; i < v.size(); ++i) {
            char b[40];
            std::snprintf(b, sizeof b, "%s%.9g", i ? "," : "", flag ? (v[i] != 0 ? 1.0 : 0.0) : v[i]);
            s += b;
        }
        return s;
    };
    const int n_all = (int) num("block_count", 0), mtp = (int) num("nextn_predict_layers", 0);
    if (n_all < 1 || n_all > 4096 || mtp < 0 || mtp >= n_all) {
        err = path + ": " + std::to_string(n_all) + " blocks, " + std::to_string(mtp) + " of them drafters";
        return false;
    }
    pk.kv["arch"] = kArch;
    put("n_layer", n_all - mtp);
    put("n_mtp", mtp);
    const maya::MetaValue* toks = f.get("tokenizer.ggml.tokens");
    put("n_vocab", num("vocab_size", toks ? (double) toks->count : 0));
    const double embd = num("embedding_length", 0), lat = num("expert_latent_length", 0);
    put("n_expert_latent", lat > 0 ? lat : embd);
    static constexpr struct { const char* key; const char* gguf; double def; } kNum[] = {
        {"n_embd", "embedding_length", 0}, {"context_length", "context_length", 0},
        {"n_ff", "feed_forward_length", 0}, {"n_dense_lead", "leading_dense_block_count", 0},
        {"n_expert", "expert_count", 0}, {"n_expert_used", "expert_used_count", 0},
        {"n_ff_exp", "expert_feed_forward_length", 0}, {"n_expert_shared", "expert_shared_count", 1},
        {"expert_weights_scale", "expert_weights_scale", 1}, {"expert_weights_norm", "expert_weights_norm", 0},
        {"rms_eps", "attention.layer_norm_rms_epsilon", 0}, {"q_lora", "attention.q_lora_rank", 0},
        {"kv_lora", "attention.kv_lora_rank", 0}, {"k_mla", "attention.key_length_mla", 0},
        {"v_mla", "attention.value_length_mla", 0}, {"rope_dim", "rope.dimension_count", 0},
        {"rope_base", "rope.freq_base", 0}, {"rope_base_swa", "rope.freq_base_swa", 0},
        {"n_swa", "attention.sliding_window", 0}, {"ix_heads", "attention.indexer.head_count", 0},
        {"ix_dim", "attention.indexer.key_length", 0}, {"ix_top_k", "attention.indexer.top_k", 0},
        {"ix_kpool", "attention.indexer.kpool", 0}, {"ix_select_tail", "attention.indexer.kpool_select_tail", 0},
        {"hc", "hyper_connection.count", 0}, {"hc_eps", "hyper_connection.epsilon", 0},
        {"hc_magnitude", "hyper_connection.magnitude", 1}};
    for (const auto& k : kNum) put(k.key, num(k.gguf, k.def));
    pk.kv["swiglu_limit"] = list("swiglu_clamp_exp", n_all, 0, 0, false);
    pk.kv["heads"] = list("attention.head_count", n_all, 0, 0, false);
    pk.kv["swa"] = list("attention.sliding_window_pattern", n_all, 0, 0, true);
    pk.kv["indexer"] = list("attention.indexer.types", n_all, 0, 1, true);
    for (const maya::TensorInfo& t : f.tensors()) {
        ::hy4::Tensor x;
        x.name = t.name;
        x.type = t.type_name();
        x.off = f.data_start() + t.offset;
        for (uint64_t d : t.shape) x.ne.push_back((int64_t) d);
        int el = 0, by = 0;
        if (!maya::block_geometry(t.type, el, by)) {
            if (t.name.rfind("per_layer_token_embd", 0) == 0) continue;   // (the n-gram table's F8: read from the file)
            err = path + ": " + t.name + " is of a type (" + std::to_string(t.type) + ") the reader does not size";
            return false;
        }
        x.bytes = (size_t) (t.elements() / (uint64_t) el * (uint64_t) by);
        pk.t[x.name] = std::move(x);
    }
    return true;
}

inline bool read_geometry(const std::string& pack, Geometry& out, std::string& err) {
    std::error_code ec;
    out.name = std::filesystem::path(pack).filename().string();
    if (std::filesystem::is_directory(pack, ec)) {
        out.folder = true;
        if (!out.pack.read(pack, err)) return false;
        const std::string model = std::filesystem::path(out.pack.model_dir).filename().string();
        if (!model.empty()) out.name = model;
    } else {
        try {
            if (!read_gguf(pack, out.pack, err)) return false;
        } catch (const std::exception& e) {
            err = std::string("reading ") + pack + ": " + e.what();
            return false;
        }
        out.pack.dir = pack;
    }
    if (!out.pack.geo(err)) return false;
    // what the parts need beyond the engine's own checks: whole bytes a position in the pools
    if (((size_t) out.pack.g.ix_dim * 4) % (size_t) out.pack.g.ix_kpool != 0) {
        err = pack + ": indexer keys of " + std::to_string(out.pack.g.ix_dim) + " values over groups of " +
              std::to_string(out.pack.g.ix_kpool) + " positions: not whole bytes a position";
        return false;
    }
    return true;
}

// The state's shape at a context: F16 rows and F32 pools (Options::kv 0).
inline ::hy4::StateShape state_shape(const ::hy4::Geo& g, int64_t max_context) {
    int64_t ctx = max_context > 0 && max_context < g.context ? max_context : g.context;
    ctx = (ctx + g.ix_kpool - 1) / g.ix_kpool * g.ix_kpool;   // (Impl::load's rounding)
    ::hy4::StateShape s;
    s.row_b = (size_t) g.kv_row() * 2;
    s.pool_b = 4;
    s.ix_dim = g.ix_dim;
    s.kpool = g.ix_kpool;
    s.ring = ::hy4::state_ring(ctx, g.n_swa, kChunk, kChunk);
    s.swa.assign(g.swa.begin(), g.swa.begin() + g.n_layer);
    return s;
}

// The parts, in this order (docs/design/HY4-ON-HOST.md 2).
enum Part { kLatent, kPool, kRings, kTail, kParts };

inline std::vector<StatePart> state_parts(const ::hy4::Geo& g, const ::hy4::StateShape& s, int dev) {
    const int nix = s.indexed();
    const LayerRange all{0, g.n_layer};
    std::vector<StatePart> p((size_t) kParts);
    p[kLatent].name = "latent";
    p[kLatent].bytes_per_cell = s.latent_cell() * (uint64_t) nix;
    p[kLatent].blocks = nix;
    p[kPool].name = "ix_pool";
    p[kPool].bytes_per_cell = s.pool_cell() * (uint64_t) nix;
    p[kPool].blocks = nix;
    p[kRings].name = "rings";
    p[kRings].fixed_bytes = s.rings_bytes();
    p[kTail].name = "tail";
    p[kTail].tiers = Tier::host;
    p[kTail].fixed_bytes = ::hy4::kStateTail * sizeof(int32_t);
    for (StatePart& x : p) x.layers = all, x.dev = x.tiers == Tier::host ? -1 : dev;
    return p;
}

struct Weights {
    std::vector<WeightGroup> must;      // on the card
    std::vector<ExpertGroup> experts;
    uint64_t must_bytes = 0, expert_bytes = 0;
    int64_t slots = 0;
};

// The card's weights as the engine's plan counts them (hy4_model.cu dense_bytes / expert_bytes): 256 bytes of rounding a
// matrix, a trunk BF16 matrix twice (F32 on the card), 768 an expert.  The token embeddings and the n-gram table stay in
// the file; the MTP block, the drafter and the tower are not loaded on this path.
inline Weights weights(const ::hy4::Pack& pk) {
    const ::hy4::Geo& g = pk.g;
    Weights w;
    std::vector<uint64_t> dense((size_t) g.n_layer, 0), exps((size_t) g.n_layer, 0);
    std::vector<std::string> quant((size_t) g.n_layer);
    uint64_t head = 0;
    for (const auto& [n, t] : pk.t) {
        if (n.rfind("blk.", 0) == 0) {
            const int il = std::atoi(n.c_str() + 4);
            if (il < 0 || il >= g.n_layer) continue;
            if (n.find("_exps.") != std::string::npos) {
                exps[(size_t) il] += t.bytes;
                if (n.find("gate_exps") != std::string::npos) quant[(size_t) il] = t.type;
            } else {
                dense[(size_t) il] += t.bytes * (t.type == "BF16" ? 2 : 1) + 256;
            }
        } else if (n.rfind("output", 0) == 0) {
            head += t.bytes + 256;
        }
    }
    for (int il = 0; il < g.n_layer; ++il) {
        w.must.push_back({"blk." + std::to_string(il), dense[(size_t) il], "", {il, il + 1}});
        w.must_bytes += dense[(size_t) il];
        if (il < g.n_dense_lead || exps[(size_t) il] == 0) continue;
        const uint64_t each = exps[(size_t) il] / (uint64_t) g.n_expert + 768;
        w.experts.push_back({{il, il + 1}, g.n_expert, each, quant[(size_t) il], 0});
        w.expert_bytes += each * (uint64_t) g.n_expert;
        w.slots += g.n_expert;
    }
    w.must.push_back({"output", head, "", {g.n_layer, g.n_layer}});
    w.must_bytes += head;
    return w;
}

// The step's buffers on the card: an ESTIMATE of hy4_model.cu's scratch_bytes() from its largest terms (the engine makes
// its own exact plan at the load and refuses what does not fit).
inline uint64_t work_estimate(const ::hy4::Geo& g, int64_t ctx) {
    const uint64_t T = kChunk, E = (uint64_t) g.n_embd, hc = (uint64_t) g.hc, H = 64, W = 16, sub = 64;
    const uint64_t ff = (uint64_t) g.n_ff, ffe = (uint64_t) g.n_ff_exp, lat = (uint64_t) g.n_lat;
    const uint64_t kr = (uint64_t) g.kv_row(), v = (uint64_t) g.v_mla;
    uint64_t f = T * hc * E + (T * (hc + 1) + 10 * T) * E + T * H * ((uint64_t) g.k_mla + kr + (uint64_t) g.kv_lora + 2 * v);
    f += std::max(3 * T * ff, 3 * T * ffe) + 20 * T * lat + T * ((uint64_t) g.n_expert + 32) + 2 * W * (uint64_t) g.n_vocab;
    f += sub * (uint64_t) (ctx / std::max(1, g.ix_kpool) + 1) + 32 * W * (ffe + lat);
    const uint64_t f16 = T * std::max({H * v, ff, H * (uint64_t) g.kv_lora, E}) + (32u << 20) + 16 * T * ffe;
    const uint64_t att = sub * H * ((uint64_t) g.n_swa + sub + 8);
    return f * 4 + f16 * 2 + att * 6 + (160ull << 20);   // (the engine's own 96 MiB, and 64 beside the head)
}

// The RAM the CPU lane may take for copies of its experts re-coded at 4 bits (hy4_model.cu q4x_start: the IQ2_XXS form only,
// nine quarters of its bytes at most, a quarter of the machine's RAM, SAGUARO_HY4_Q4X=0 none, SAGUARO_HY4_Q4X_GB at most).
// The experts themselves are read through the page cache, which gives way by itself: not booked.
inline uint64_t copies_bytes(const Weights& w, uint64_t ram_total) {
    const char* mode = std::getenv("SAGUARO_HY4_Q4X");
    if (mode && std::atoi(mode) != 1 && std::atoi(mode) != 2) return 0;
    uint64_t b = 0;
    for (const ExpertGroup& e : w.experts) {
        if (e.quant != "IQ2_XXS") return 0;   // (every layer of the form, or none)
        b += e.bytes_per_expert * (uint64_t) e.n / 4 * 9;
    }
    uint64_t most = ram_total / 4;
    if (const char* gb = std::getenv("SAGUARO_HY4_Q4X_GB")) most = (uint64_t) (std::max(0.0, std::atof(gb)) * 1e9);
    return std::min(b, most);
}

inline int64_t answer_reserve_cells() {
    for (const saguaro::config::FamilyAnswerReserve& row : saguaro::config::kAnswerReserve)
        if (std::string_view(kFamily) == row.family) return row.cells;
    return 32768;
}

inline ModelSpec empty_spec() {
    ModelSpec s;
    s.info.family = kFamily;
    s.info.architecture = kArch;
    s.answer_reserve = answer_reserve_cells();
    return s;
}

inline ModelSpec describe(const Geometry& geo, const ModelConfig& cfg) {
    const ::hy4::Geo& g = geo.pack.g;
    ModelSpec s = empty_spec();
    s.info.name = geo.name;
    s.info.trained_context = g.context;
    s.info.vocab = g.n_vocab;
    s.info.layers = g.n_layer;
    s.caps.parallel = {ParallelMode::cpu_lane};
    s.det = DeterminismClass::E1;   // (an expert's sums differ in rounding between the card and the CPU)
    const ::hy4::StateShape shape = state_shape(g, cfg.max_context);
    const int dev = cfg.devices.empty() ? 0 : cfg.devices.front();
    s.state = state_parts(g, shape, dev);
    Weights w = weights(geo.pack);
    const int64_t ctx = cfg.max_context > 0 ? std::min<int64_t>(cfg.max_context, g.context) : g.context;
    const uint64_t work = work_estimate(g, ctx);
    s.scratch = [work](const StepShape&) { return work; };
    Placement p;
    if (cfg.devices.size() > 1) {
        p.notes.push_back("hy4: several cards are not on this path yet (docs/design/HY4-ON-HOST.md, unit 5): name one");
    } else if (!cfg.layout.empty() && cfg.layout != "single" && cfg.layout != "exec") {
        p.notes.push_back("hy4: layout '" + cfg.layout + "': this path has 'single'");
    } else {
        p.layout = "single";
        DevicePlace d;
        d.dev = dev;
        d.role = "every layer";
        d.layers = {0, g.n_layer};
        d.weight_bytes = w.must_bytes;
        d.work_bytes = work;
        // the engine keeps the same share of every layer's experts, so a slot is the average expert
        d.cache_slots = w.slots;
        d.cache_slot_bytes = w.slots ? (w.expert_bytes + (uint64_t) w.slots - 1) / (uint64_t) w.slots : 0;
        d.cache_min_slots = 0;
        p.devices.push_back(d);
        p.expert_ram_bytes = copies_bytes(w, ::mm3::os::ram_total());
        p.logits_dev = -1;
        p.notes.push_back("routed experts without a slot run on the CPU from the model's file (page cache)");
    }
    s.placement = std::move(p);
    s.must = std::move(w.must);
    s.experts = std::move(w.experts);
    return s;
}

}  // namespace saguaro::model::hy4fam
