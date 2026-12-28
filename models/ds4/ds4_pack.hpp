// models/ds4/ds4_pack.hpp - a DS4 pack's sizes from its text headers (<pack>/ds4.txt + tensors.txt; no weight is
// read) and the declaration the model host gets from them (describe_host): the conversation's state as the engine lays
// it out per layer (src/ds4/ds4_model.hpp's HostLayout; Ds4Model::bind compares the two and refuses a difference), the
// weights and the routed experts of the one card served so far. Pure host code.
#pragma once

#include "ds4/ds4_spec.hpp"
#include "../../src/ds4/ds4_work_mem.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace saguaro::model::ds4 {

struct Pack {
    Geometry g;
    std::string arch, format;
    int window = 0, engram_ngram = 0, engram_heads = 0, engram_hd = 0;
    int mtp_blocks = 0;               // the DSpark blocks the tensors hold
    uint64_t dense_bytes = 0;         // the trunk's tensors but the routed experts
    uint64_t expert_bytes = 0;        // every routed expert of the trunk
    uint64_t expert_max = 0;          // the largest one (a cache slot)
    uint64_t mtp_bytes = 0;           // the drafter's blocks, experts included (not loaded on the host yet)
    uint64_t host_bytes = 0;          // the token embedding and the Engram tables: never on the card
    int64_t experts = 0;              // the routed experts counted
    maya::ds4::WorkGeo work;          // what the engine's own buffers are sized by (ctx: describe_host's)
};

// "layers.<il>.ffn.experts.<e>.<role>" -> il, e
inline bool expert_name(const std::string& n, int& il, int& e) {
    int at = 0;
    return std::sscanf(n.c_str(), "layers.%d.ffn.experts.%d.%n", &il, &e, &at) == 2 && at > 0;
}

// The pack's sizes. False + err: a header missing, a tensor line that does not parse, experts missing.
inline bool read_pack(const std::string& dir, Pack& p, std::string& err) {
    std::vector<std::pair<std::string, std::string>> kv;
    if (!parse_ds4_txt(dir, kv, err)) return false;
    p.g = geometry_from_ds4_txt(dir, err);
    if (!err.empty()) return false;
    std::string d = dir;   // (the pack is the folder <model>/maya-ds4: the model's name is the folder above it)
    while (d.size() > 1 && d.back() == '/') d.pop_back();
    const size_t cut = d.find_last_of('/');
    p.g.name = d.substr(cut == std::string::npos ? 0 : cut + 1);
    if (p.g.name == "maya-ds4" && cut != std::string::npos && cut > 0) {
        const size_t up = d.find_last_of('/', cut - 1);
        p.g.name = d.substr(up == std::string::npos ? 0 : up + 1, cut - (up == std::string::npos ? 0 : up + 1));
    }
    p.arch = get_str(kv, "arch");
    p.format = get_str(kv, "format");
    p.window = (int) get_num(kv, "sliding_window");
    if (std::ifstream e(dir + "/engram.bin", std::ios::binary); e) {   // (the engine's source of the look-back)
        char magic[4] = {};
        int32_t hdr[6] = {};
        e.read(magic, 4);
        e.read((char*) hdr, sizeof hdr);
        if (!e || std::memcmp(magic, "DSE1", 4) != 0 || hdr[2] < 0 || hdr[2] > 64) {
            err = dir + "/engram.bin: unreadable (not DSE1)";
            return false;
        }
        p.engram_ngram = hdr[2], p.engram_heads = std::max(0, hdr[3]), p.engram_hd = std::max(0, hdr[4]);
    } else if (p.arch != "ernie55") {
        err = dir + "/engram.bin: not found";
        return false;
    }
    const double factor = std::atof(get_str(kv, "rope_scaling.factor", "1").c_str());
    if (factor > 1) p.g.trained_context = (int64_t) ((double) p.g.trained_context * factor);

    {
        maya::ds4::WorkGeo& w = p.work;
        auto n = [&](const char* k) { return (size_t) std::max<int64_t>(0, (int64_t) get_num(kv, k)); };
        w.vocab = n("vocab_size"), w.dim = n("hidden_size"), w.hc = n("hc_mult"), w.heads = n("num_attention_heads");
        w.hd = n("head_dim"), w.q_lora = n("q_lora_rank"), w.o_lora = n("o_lora_rank"), w.o_groups = n("o_groups");
        w.ff = n("moe_intermediate_size"), w.win = n("sliding_window"), w.ix_heads = n("index_n_heads");
        w.ix_hd = n("index_head_dim"), w.ix_topk = n("index_topk"), w.cand_topk = n("candidate_topk_blocks");
        w.cand_blk = n("candidate_block_size"), w.cand_src = !get_str(kv, "candidate_source_layer_id").empty() &&
                                                             std::atoi(get_str(kv, "candidate_source_layer_id").c_str()) >= 0;
        w.eg_layers = p.engram_ngram > 0 ? split_ints(get_str(kv, "engram_layer_ids")).size() : 0;
        w.eg_cols = (size_t) (std::max(1, p.engram_ngram) - 1) * (size_t) p.engram_heads, w.eg_hd = (size_t) p.engram_hd;
    }

    std::ifstream f(dir + "/tensors.txt");
    if (!f) {
        err = dir + "/tensors.txt: not found";
        return false;
    }
    std::vector<uint64_t> eb((size_t) std::max(0, p.g.layers) * (size_t) std::max(0, p.g.n_experts), 0);
    std::string line;
    int no = 0;
    while (std::getline(f, line)) {
        ++no;
        std::istringstream ss(line);
        std::string t, name, type;
        long long file = -1;
        unsigned long long off = 0, bytes = 0;
        if (!(ss >> t) || t != "t") continue;
        if (!(ss >> name >> type >> file >> off >> bytes)) {
            err = dir + "/tensors.txt line " + std::to_string(no) + ": not `t <name> <type> <file> <offset> <bytes>`";
            return false;
        }
        int il = 0, e = 0;
        if (name.rfind("mtp.", 0) == 0) {
            p.mtp_bytes += bytes;
            p.mtp_blocks = std::max(p.mtp_blocks, std::atoi(name.c_str() + 4) + 1);
        } else if (expert_name(name, il, e)) {
            if (il < 0 || il >= p.g.layers || e < 0 || e >= p.g.n_experts) {
                err = dir + "/tensors.txt line " + std::to_string(no) + ": " + name + " is past ds4.txt's " +
                      std::to_string(p.g.layers) + " layers of " + std::to_string(p.g.n_experts) + " experts";
                return false;
            }
            eb[(size_t) il * (size_t) p.g.n_experts + (size_t) e] += bytes;
        } else if (name.find(".engram.embed.") != std::string::npos || name == "embed.weight") {
            p.host_bytes += bytes;      // (the Engram tables: read from the files; the embedding: host rows)
        } else if (name.rfind("vision.", 0) != 0 && name.rfind("aligner.", 0) != 0 && name.rfind("image_", 0) != 0) {
            p.dense_bytes += bytes;     // (the tower's are its own program's)
        }
    }
    for (int il = 0; il < p.g.layers; ++il)
        for (int e = 0; e < p.g.n_experts; ++e) {
            const uint64_t b = eb[(size_t) il * (size_t) p.g.n_experts + (size_t) e];
            if (b == 0) {
                if (il < p.g.dense_layers) continue;
                err = dir + "/tensors.txt: layer " + std::to_string(il) + " expert " + std::to_string(e) + " is not in it";
                return false;
            }
            p.expert_bytes += b, p.expert_max = std::max(p.expert_max, b), ++p.experts;
        }
    if (p.dense_bytes == 0) {
        err = dir + "/tensors.txt: no weights";
        return false;
    }
    p.g.has_drafter = p.g.has_drafter && p.mtp_blocks > 0;
    p.g.weights_bytes_per_layer = p.g.layers > 0 ? (int64_t) (p.dense_bytes / (uint64_t) p.g.layers) : 0;
    p.g.expert_bytes = (int64_t) p.expert_max;
    return true;
}

// ---- the conversation's state as the engine lays it out (one card, the trunk) ------------------------------

// The window ring's row (kKvFp8: d codes, d/32 scales, padded to 16; ds4_kernels.cuh's kv_row_bytes).
constexpr uint64_t win_row_bytes(int d) { return d <= 0 ? 0 : ((uint64_t) d + (uint64_t) d / 32 + 15) / 16 * 16; }

struct StateLayout {
    struct Source {
        int layer = 0, ratio = 1;
        bool ik = false;   // an indexer layer reads this source: its index keys are kept
    };
    std::vector<Source> sources;
    uint64_t win_bytes = 0;                // a layer's window ring
    std::vector<uint64_t> comp_bytes;      // [layer] a compressor's partial group, kv and score each (0: none)
    uint64_t ckv_row = 0, ik_row = 0;      // a row a completed group of `ratio` positions
    int tail = 0;                          // the Engram's look-back, tokens
    // the rings part: per layer win, kv, score, each on a 256-byte boundary
    std::vector<uint64_t> win_at, kv_at, score_at;
    uint64_t rings_bytes = 0;
};

// A cell's share of a source's rows: rows [0, pos / ratio) end within pos cells.
constexpr uint64_t cell_bytes(uint64_t row, int ratio) { return (row + (uint64_t) ratio - 1) / (uint64_t) ratio; }

inline bool state_layout(const Pack& p, StateLayout& s, std::string& err) {
    const Geometry& g = p.g;
    if (g.layers <= 0 || (int) g.compress_ratios.size() < g.layers || g.head_dim <= 0 || p.window <= 0) {
        err = "ds4.txt: num_hidden_layers, compress_ratios (one a layer), head_dim and sliding_window are needed";
        return false;
    }
    auto has = [](const std::vector<int>& v, int il) { return std::find(v.begin(), v.end(), il) != v.end(); };
    s.win_bytes = (uint64_t) p.window * win_row_bytes(g.head_dim);
    s.ckv_row = ckv_row_bytes(g.head_dim), s.ik_row = ik_row_bytes(g.index_head_dim);
    s.tail = std::max(0, p.engram_ngram - 1);
    uint64_t at = 0;
    auto put = [&at](uint64_t bytes) {
        const uint64_t a = at;
        at += (bytes + 255) / 256 * 256;
        return a;
    };
    for (int il = 0; il < g.layers; ++il) {
        const int r = g.compress_ratios[(size_t) il];
        const bool src = has(g.kv_source_layers, il);
        if (src && r < 1) {
            err = "layer " + std::to_string(il) + ": a KV source of compress ratio " + std::to_string(r);
            return false;
        }
        if (src) s.sources.push_back({il, r, false});
        if (r > 0 && (s.sources.empty() || s.sources.back().ratio != r)) {
            err = "layer " + std::to_string(il) + ": compress ratio " + std::to_string(r) +
                  " without a KV source of that ratio before it";
            return false;
        }
        if (r > 0 && has(g.index_source_layers, il)) s.sources.back().ik = true;
        const uint64_t comp = src && r > 1 ? (uint64_t) r * (uint64_t) g.head_dim * 4 : 0;
        s.comp_bytes.push_back(comp);
        s.win_at.push_back(put(s.win_bytes));
        s.kv_at.push_back(comp ? put(comp) : 0);
        s.score_at.push_back(comp ? put(comp) : 0);
    }
    s.rings_bytes = at;
    return true;
}

// The state parts, in the order Ds4Model reads them: rings, a kv part a source, an index part a source that keeps
// keys, the Engram's tail (host; absent without an Engram).
inline std::vector<StatePart> host_state(const Pack& p, const StateLayout& s, int dev) {
    std::vector<StatePart> v;
    auto part = [&](std::string name, uint64_t cell, uint64_t fixed, int il) {
        StatePart q;
        q.name = std::move(name);
        q.tiers = Tier::vram;
        q.bytes_per_cell = cell, q.fixed_bytes = fixed;
        q.layers = il < 0 ? LayerRange{0, p.g.layers} : LayerRange{il, il + 1};
        q.dev = dev;
        v.push_back(q);
    };
    part("rings", 0, s.rings_bytes, -1);
    for (const auto& c : s.sources) part("kv." + std::to_string(c.layer), cell_bytes(s.ckv_row, c.ratio), 0, c.layer);
    for (const auto& c : s.sources)
        if (c.ik) part("index_keys." + std::to_string(c.layer), cell_bytes(s.ik_row, c.ratio), 0, c.layer);
    if (s.tail > 0) {
        part("engram_tail", 0, (uint64_t) s.tail * 4, -1);
        v.back().tiers = Tier::host;
        v.back().dev = kAnyDevice;
    }
    return v;
}

// The engine's own buffers beside the weights, by its own sizes (src/ds4/ds4_work_mem.hpp). The prompt path's rows lie
// in expert slots where the pack is a GGUF and the card's room for experts holds them twice; else they are its own.
struct Work {
    uint64_t window = 0, chunk = 0, ring = 0, multi = 0, own_kv = 0;   // (own_kv: the load's own small conversation)
    uint64_t lane = 0;      // the pulls' slots, only on a card that does not hold every expert
    uint64_t pinned = 0;    // host: the embedding as BF16 rows, a prompt chunk's rows, the stages
    uint64_t engram = 0;    // host: the Engram rows' cache (plain RAM)
    size_t rows = 0;        // the prompt chunk planned: the engine takes no longer one (Options::host_chunk)
    bool lends = false;     // its rows lie in expert slots
    uint64_t card() const { return window + chunk + ring + multi + own_kv; }
};
inline constexpr int64_t kOwnKvPositions = 4096;     // (ds4_model.cu's kHostScratch)

// vram 0: not known, the rows booked as the engine's own
inline Work work_of(const Pack& p, const StateLayout& s, int64_t ctx, uint64_t vram, int chats = 1) {
    maya::ds4::WorkGeo g = p.work;
    g.ctx = (size_t) std::max<int64_t>(1, ctx);
    const bool files = p.format == "gguf";   // (its experts read in place: only then may they lend, and stream)
    const auto on = [](const char* k) { const char* v = std::getenv(k); return v == nullptr || std::atoi(v) != 0; };
    Work w;
    w.window = maya::ds4::window_work_bytes(g);
    w.ring = maya::ds4::ring_work_bytes((size_t) p.expert_max);
    w.multi = maya::ds4::multi_work_bytes(g, (size_t) s.ckv_row, (size_t) s.ik_row);
    w.own_kv = s.rings_bytes;
    for (const auto& c : s.sources) {
        const uint64_t rows = (uint64_t) std::min<int64_t>((ctx + c.ratio - 1) / c.ratio, kOwnKvPositions / c.ratio) + 1;
        w.own_kv += (rows * s.ckv_row + 255) / 256 * 256 + (c.ik ? (rows * s.ik_row + 255) / 256 * 256 : 0);
    }
    w.lane = files ? 16 * ((p.expert_max + 255) / 256 * 256) : 0;
    // what the card has for experts with every chat at the whole context, as bind() keeps it free
    const uint64_t slabs = maya::ds4::chunk_work_bytes(g, (size_t) vram, 0);
    uint64_t taken = p.dense_bytes + w.window + slabs + w.ring + w.multi + w.own_kv + w.lane, cells = 0;
    for (const auto& c : s.sources)
        cells += (uint64_t) (ctx / c.ratio + 1) * (s.ckv_row + (c.ik ? s.ik_row : 0));
    const uint64_t n = (uint64_t) std::max(1, chats);
    taken += n * (s.rings_bytes + cells) + (n + 1) * g.vocab * 4;
    maya::ds4::ChunkPick pick;
    if (files && on("SAGUARO_DS4_BORROW") && on("SAGUARO_DS4_FLOW") && vram > taken)
        pick = maya::ds4::chunk_pick(g, (size_t) vram, (size_t) (vram - taken));
    w.rows = pick.rows, w.lends = pick.lends;
    w.chunk = w.lends ? slabs : maya::ds4::chunk_work_bytes(g, (size_t) vram, w.rows);
    w.pinned = (uint64_t) g.vocab * g.dim * 2 + maya::ds4::chunk_pinned_bytes(g, w.rows) +
               maya::ds4::staging_pinned_bytes(g, (size_t) s.ckv_row, (size_t) s.ik_row, s.sources.size(), w.rows,
                                               (size_t) p.expert_max, files);
    w.engram = maya::ds4::engram_cache_bytes(g);
    return w;
}

// The card's memory, as the host said it (0: it did not)
inline uint64_t vram_of(const ModelConfig& cfg) {
    const int dev = cfg.devices.empty() ? 0 : cfg.devices[0];
    for (const auto& f : cfg.topology.devices)
        if (f.id == dev) return f.vram_bytes;
    return 0;
}

// What the host is told. A pack that does not read, or a shape not served yet, declares no placement but its reason
// (Placement::notes): the plan says it, bind() refuses with it.
inline ModelSpec describe_host(const ModelConfig& cfg) {
    Pack p;
    StateLayout lay;
    std::string why;
    const bool ok = read_pack(cfg.pack, p, why) && (p.arch != "ernie55" || (why = "ERNIE-5.5's MLA caches are not on the model host yet", false)) &&
                    state_layout(p, lay, why);
    Geometry g = p.g;
    g.has_drafter = false, g.vision = false;   // (units 4 and 6: not offered before they run)
    ModelSpec s = describe(g);
    s.caps = Caps{};
    s.caps.keep_read = true;
    s.state.clear();
    Placement pl;
    pl.layout = "single";
    if (ok && cfg.devices.size() > 1)
        why = "DeepSeek-V4.1 runs on one card on the model host so far (" + std::to_string(cfg.devices.size()) + " named)";
    const int dev = cfg.devices.empty() ? 0 : cfg.devices[0];
    if (ok) {
        s.state = host_state(p, lay, dev);
        if (!s.must.empty()) s.must[0].bytes = p.dense_bytes / (uint64_t) p.g.layers;
    }
    if (!why.empty()) {
        pl.notes.push_back("ds4: " + why);
        s.placement = pl;
        return s;
    }
    DevicePlace d;
    d.dev = dev;
    d.role = "every layer";
    d.layers = LayerRange{0, p.g.layers};
    d.weight_bytes = p.dense_bytes;
    const Work w = work_of(p, lay, cfg.max_context > 0 ? cfg.max_context : p.g.trained_context, vram_of(cfg),
                           cfg.parallel);
    d.work_bytes = w.card();
    d.host_bytes = w.pinned + w.engram;
    d.cache_stream_bytes = w.lane;
    d.cache_slot_bytes = p.expert_max;
    d.cache_slots = p.experts;
    pl.devices.push_back(d);
    // the experts past the card are copied into RAM at the load: with them up to two spare slots a layer, and a GiB for the
    // few more the engine's own fill of the card may leave out of it (copy_experts copies all of them or none)
    pl.expert_ram_bytes = p.expert_bytes + 2ull * (uint64_t) p.g.layers * p.expert_max + (1ull << 30);
    pl.logits_dev = dev;
    s.placement = pl;
    return s;
}

}  // namespace saguaro::model::ds4
