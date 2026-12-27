// models/mm3/mm3_spec.hpp - the MiniMax-M3.1-Flash family's declaration (docs/design/MM3-ON-HOST.md): the pack's geometry
// and tensors read by the engine's own reader (src/mm3/mm3_pack.hpp, mm3_geo.hpp, mm3_sizes.hpp - no GPU header), the
// conversation's state parts, and the placement: the layer split, each card's weights, buffers and expert slots.
//
// A card ("stage") holds a run of layers and five state parts for them, each `layers` runs of rows by position:
//   k, v        the K / V codes: n_kv x 128 int8 a position a layer (rows rotated, --kv-cache int8: today's default)
//   k_scale, v_scale   their scales: n_kv F32
//   index       the index keys: 128 BF16 (always on the card: every token scores them all)
// With a window (--kv-window) the K / V parts hold their newest positions on the card and the older ones in the host's
// pinned RAM (Tier::both); a prompt chunk copies the host blocks it kept into the gather slots, a token reads them in place.
#pragma once

#include "saguaro/config/tuning_table_generated.hpp"
#include "saguaro/model/model.hpp"

#include "mm3_geo.hpp"
#include "mm3_gguf_host.hpp"
#include "mm3_kv_fmt.hpp"
#include "mm3_model.hpp"
#include "mm3_pack.hpp"
#include "mm3_sizes.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace saguaro::model::mm3 {

inline constexpr const char* kFamily = "mm3";
inline constexpr int kMaxRows = 8;         // the engine's conversations at most (mm3_model.cu's load)
inline constexpr int kParts = 5;           // the state parts a stage
inline constexpr int kKvFmt = ::mm3::k::kKvI8;
inline constexpr int64_t kGatherFrom = 32768;   // a context past this may be windowed: gather slots are booked
inline constexpr int64_t kGatherMost = 2048;    // ... at most this many blocks (the rest read over PCIe)
inline constexpr uint64_t kPage = 2ull << 20;   // a device allocation's rounding, a shrinking region's granule

// The pack as the engine reads it (its files mapped, not read).
struct Shape {
    ::mm3::Pack pk;
    ::mm3::Geo g{};
    bool gguf = false;
    int64_t trained = 0;
};

inline std::shared_ptr<const Shape> read_shape(const std::string& dir, std::string& err) {
    auto s = std::make_shared<Shape>();
    if (!s->pk.load(dir, err) || !s->g.read(s->pk, err)) return nullptr;
    s->gguf = ::mm3::is_gguf(s->pk);
    s->trained = (int64_t) s->pk.num("max_position_embeddings");
    return s;
}

// What the family takes from the environment until the host has a setting for it: a prompt chunk's tokens
// (saguaro-mm3's --chunk) and the staging slots a card (--staging).
inline int env_int(const char* name, int def, int lo, int hi) {
    const char* v = ::mm3::env(name);
    return v == nullptr ? def : std::clamp(std::atoi(v), lo, hi);
}
inline int chunk_tokens() { return env_int("MM3_CHUNK", 1024, 64, 16384); }
inline int staging_slots() { return env_int("MM3_STAGING", 48, 16, 512); }

struct Stage {
    int dev = 0;
    int begin = 0, end = 0;   // its layers
};

// A routed expert's blob of layer li, bytes (Impl::expert_layout: nine pieces, or a GGUF's three, each aligned).
inline uint64_t expert_bytes(const Shape& s, int li) {
    const std::string e = ::mm3::P + "layers." + std::to_string(li) + ".block_sparse_moe.experts.0.";
    uint64_t b = 0;
    for (const char* r : {"w1", "w3", "w2"})
        for (const char* q : {".weight", ".trellis", ".suh", ".svh"})
            if (const ::mm3::Tensor* t = s.pk.get(e + r + q)) b += ::mm3::up(t->bytes);
    return b;
}

// The gather slots a card (key blocks): a wide prompt read's buffer, none without wide_read.
inline int gather_blocks(const ModelConfig& cfg, int64_t ctx, int blk) {
    return cfg.wide_read && ctx > kGatherFrom ? (int) std::min<int64_t>(kGatherMost, (ctx + blk - 1) / blk) : 0;
}
// The expert slots of a card at the load: the host's count, and where the plan runs no window the ones that fit in the
// room booked for the gather slots, which are then not allocated.  all: the card's experts; -1 (every one) stays.
inline int64_t load_slots(int64_t planned, int64_t all, uint64_t slot_bytes, uint64_t read_bytes, bool windowed) {
    if (planned < 0 || windowed || slot_bytes == 0) return planned;
    return std::min(std::max(planned, all), planned + (int64_t) (read_bytes / slot_bytes));
}
inline uint64_t gather_bytes(const ::mm3::Geo& g, int blocks, int64_t ctx) {
    if (blocks <= 0) return 0;
    return (uint64_t) blocks * g.blk * ::mm3::k::kv_bytes(kKvFmt, kKvFmt, (size_t) g.n_kv) +
           ((uint64_t) (ctx + g.blk - 1) / g.blk + 1) * 4 + 6 * kPage;
}

// The pinned expert pool: the plan's expert RAM less what the conversations keep in RAM - the windowed K/V's host tier
// (kv_pinned) and, to park them, the rest of every row's state, at most a quarter of the host's room.
inline uint64_t pool_bytes(uint64_t expert_ram, uint64_t host_capacity, uint64_t kv_pinned, uint64_t state_bytes) {
    const uint64_t keep = kv_pinned + std::min(state_bytes > kv_pinned ? state_bytes - kv_pinned : 0, host_capacity / 4);
    return std::min(expert_ram, host_capacity > keep ? host_capacity - keep : 0);
}

inline uint64_t kv_layer_bytes(const ::mm3::Geo& g) {   // a layer's state of one position
    return ::mm3::k::kv_bytes(kKvFmt, kKvFmt, (size_t) g.n_kv) + (uint64_t) g.ix_dim * 2;
}

// The device buffers of a prompt chunk of T tokens (mm3_model.cu's load, the same list) and of a token's window.
inline uint64_t chunk_buffers(const Shape& s, int T, int64_t ctx) {
    const ::mm3::Geo& g = s.g;
    const uint64_t t = (uint64_t) T, dim = (uint64_t) g.dim, k = (uint64_t) g.k_exp;
    const uint64_t ffmax = (uint64_t) std::max({g.ff_dense, g.ff_shared, g.ff});
    const uint64_t heads = (uint64_t) g.n_head * g.hd, kvh = (uint64_t) g.n_kv * g.hd, nblk = (uint64_t) (ctx + g.blk - 1) / g.blk;
    uint64_t f = t * (5 * dim + 2 * heads + 2 * kvh + (uint64_t) (g.ix_heads + 1) * g.ix_dim + 2 * ffmax + g.n_exp + k + k * dim);
    f += t * g.ix_heads * (nblk + g.topk) + t * (1 + 3 * k);                      // (block scores, the kept blocks, ids)
    uint64_t b = f * 4 + t * (dim + heads) * 2 + std::max(t * k * g.ff, t * ffmax) * 2;
    b += 16ull * 8 * (g.ff + dim) * 4;                                            // (a window's experts)
    if (const int sp = ::mm3::attn_splits_of(g); sp > 1) b += 16ull * g.n_kv * sp * 16 * 130 * 4;   // (its attention's parts)
    // the small fixed ones: bounds, inv_dev, cpu_d, plan_d, turbo_d, win_plan_d, prof_d, a host-free layer's exp_tab
    b += (uint64_t) (g.n_exp + 1 + g.n_rot / 2 + g.dim + 4) * 4 + 16 * 8 + 16 + (16 * 8 * (8 * 2 + 4 * 3) + 64);
    b += (uint64_t) g.n_layers * g.n_exp * (4 + 8);
    if (s.gguf) b += 4ull * g.ix_heads * g.ix_dim * dim;                          // (an indexer projection in F32)
    return b;
}

inline const ::mm3::Tensor* head_tensor(const Shape& s) {
    return s.pk.get(s.gguf ? "language_model.lm_head.weight" : "language_model.lm_head.trellis");
}

inline uint64_t card_vram(const ModelConfig& cfg, int dev) {
    for (const exec::DeviceFact& d : cfg.topology.devices)
        if (d.id == dev) return d.vram_bytes;
    return 0;
}

// The layers over the cards by what each needs against each card's memory (the engine's split_layers); empty + why.
inline std::vector<Stage> stages_of(const Shape& s, const ModelConfig& cfg, int64_t ctx, std::string& why) {
    const ::mm3::Geo& g = s.g;
    const std::vector<int> devs = cfg.devices.empty() ? std::vector<int>{0} : cfg.devices;
    std::vector<double> w, cap;
    for (int li = 0; li < g.n_layers; ++li)
        w.push_back((double) ::mm3::dense_bytes(s.pk, g, li) +
                    (g.moe[(size_t) li] ? (double) g.n_exp * (double) expert_bytes(s, li) : 0.0) +
                    (double) std::max(1, cfg.parallel) * (double) ctx * (double) kv_layer_bytes(g));
    bool known = true;
    for (int d : devs) known = known && card_vram(cfg, d) > 0;
    for (size_t i = 0; i < devs.size(); ++i) {
        const double all = known ? (double) card_vram(cfg, devs[i]) : 16.0 * (1u << 30);   // (no facts: equal cards)
        const ::mm3::Tensor* h = head_tensor(s);
        const double head = i + 1 == devs.size() ? (h ? (double) h->bytes : 0.0) + 32.0 * g.vocab * 4 : 0.0;
        cap.push_back(std::max(all - head, 0.05 * all));
    }
    const std::vector<int> at = ::mm3::split_layers(w, cap);
    std::vector<Stage> st;
    for (size_t i = 0; i < devs.size(); ++i) {
        Stage x;
        x.dev = devs[i];
        x.begin = (int) (std::lower_bound(at.begin(), at.end(), (int) i) - at.begin());
        x.end = (int) (std::upper_bound(at.begin(), at.end(), (int) i) - at.begin());
        if (x.begin == x.end) {
            why = "mm3: card " + std::to_string(x.dev) + " gets no layer of the " + std::to_string(g.n_layers) + ": name fewer cards";
            return {};
        }
        st.push_back(x);
    }
    return st;
}

// Why this family cannot serve the config (empty: it can).
inline std::string refusal_of(const ModelConfig& cfg) {
    if (cfg.parallel > kMaxRows)
        return "mm3: at most " + std::to_string(kMaxRows) + " conversations at once (--parallel " + std::to_string(cfg.parallel) + ")";
    if (cfg.lookup || cfg.draft > 0)
        return "mm3: drafts are not on the model host yet (" + (cfg.lookup ? std::string("prompt lookup") : "--draft " + std::to_string(cfg.draft)) + ")";
    if (cfg.tp > 1) return "mm3: tensor parallel is not on the model host yet";
    if (!cfg.layout.empty() && cfg.layout != "layer-split") return "mm3: no layout '" + cfg.layout + "' (layer-split)";
    if (::mm3::env("MM3_IC_STREAM") != nullptr) return "mm3: SAGUARO_MM3_IC_STREAM is not on the model host";
    for (const exec::DeviceFact& d : cfg.topology.devices)
        if (d.cc_major > 0 && d.cc_major < 7)
            return "mm3: card " + std::to_string(d.id) + " is below compute capability 7.0 (a V100 or newer)";
    return {};
}

inline ModelSpec empty_spec() {
    ModelSpec s;
    s.info.family = kFamily;
    s.info.architecture = "minimax-m3";
    return s;
}

inline ModelSpec describe(const Shape& sh, const ModelConfig& cfg) {
    const ::mm3::Geo& g = sh.g;
    ModelSpec s = empty_spec();
    s.info.name = sh.pk.str("quant_name", "MiniMax-M3.1-Flash");
    s.info.trained_context = sh.trained;
    s.info.vocab = g.vocab;
    s.info.layers = g.n_layers;
    s.caps.layer_pause = false;
    s.caps.kv_host_tier = true;
    s.caps.parallel = {ParallelMode::layer_split, ParallelMode::cpu_lane};
    s.answer_reserve = 32768;
    for (const config::FamilyAnswerReserve& r : config::kAnswerReserve)
        if (std::string_view(r.family) == kFamily) s.answer_reserve = r.cells;

    const int64_t ctx = cfg.max_context > 0 ? cfg.max_context : sh.trained;
    Placement pl;
    pl.layout = "layer-split";
    pl.logits_dev = -1;   // (the engine reads the head's rows back; the host picks)
    std::string why = refusal_of(cfg);
    const std::vector<Stage> st = why.empty() ? stages_of(sh, cfg, ctx, why) : std::vector<Stage>{};
    if (!why.empty()) {
        pl.notes.push_back(why);
        s.placement = pl;
        return s;
    }
    const int T = chunk_tokens(), slots = staging_slots();
    for (size_t i = 0; i < st.size(); ++i) {
        const Stage& x = st[i];
        const bool last = i + 1 == st.size();
        DevicePlace d;
        d.dev = x.dev;
        for (const exec::DeviceFact& f : cfg.topology.devices)
            if (f.id == x.dev) d.numa = f.numa_node;
        d.layers = {x.begin, x.end};
        d.role = "stage " + std::to_string(i) + " layers " + std::to_string(x.begin) + "-" + std::to_string(x.end - 1);
        uint64_t blob = 0, big = 0;
        int moe = 0;
        for (int li = x.begin; li < x.end; ++li) {
            d.weight_bytes += ::mm3::dense_bytes(sh.pk, g, li);
            const std::string pre = ::mm3::P + "layers." + std::to_string(li) + ".";
            for (auto it = sh.pk.t.lower_bound(pre); it != sh.pk.t.end() && it->first.compare(0, pre.size(), pre) == 0; ++it)
                big += it->first.find(".experts.") == std::string::npos && it->second.bytes >= (1u << 20) ? 1 : 0;
            if (!g.moe[(size_t) li]) continue;
            ++moe;
            const uint64_t e = expert_bytes(sh, li);
            blob = std::max(blob, e);
            s.experts.push_back({{li, li + 1}, g.n_exp, e, sh.pk.str("gguf.experts", "EXL3"), 0});
        }
        if (last) {
            if (const ::mm3::Tensor* h = head_tensor(sh)) d.weight_bytes += h->bytes;
            d.weight_bytes += (uint64_t) g.dim * 4;
        }
        s.must.push_back({"dense", d.weight_bytes, sh.pk.str("gguf.dense", "EXL3"), {x.begin, x.end}});
        d.work_bytes = chunk_buffers(sh, T, ctx) + (moe ? (uint64_t) slots * blob : 0) + (last ? 32ull * g.vocab * 4 : 0);
        d.read_bytes = gather_bytes(g, gather_blocks(cfg, ctx, g.blk), ctx);
        d.work_bytes += d.read_bytes;
        d.scratch_bytes = sh.gguf ? ::mm3::gg::scratch_bytes() : (160ull << 20);   // (EXL3: x3::blas_enable's 160 MB)
        d.slack_bytes = (big + 40 + (uint64_t) moe) * kPage;   // (big matrices, ~40 buffers, each layer's expert region)
        d.host_bytes = 4 * blob + (uint64_t) T * g.dim * 4 + (last ? 32ull * g.vocab * 4 : 0) + (16ull << 20);
        if (moe) {
            d.cache_slot_bytes = blob;
            d.cache_slots = (int64_t) moe * g.n_exp;
            d.cache_min_slots = moe;   // (Model::give_way leaves each layer one)
        }
        pl.devices.push_back(d);

        const uint64_t n = (uint64_t) (x.end - x.begin);
        auto part = [&](const char* name, uint64_t row, Tier tiers = Tier::both) {
            StatePart p;
            p.name = std::string(name) + "." + std::to_string(i);
            p.tiers = tiers;
            p.bytes_per_cell = n * row;
            p.layers = {x.begin, x.end};
            p.dev = x.dev;
            p.blocks = (int) n;
            s.state.push_back(p);
        };
        part("k", (uint64_t) g.n_kv * ::mm3::k::kv_code_bytes(kKvFmt));
        part("k_scale", (uint64_t) g.n_kv * ::mm3::k::kv_scale_bytes(kKvFmt));
        part("v", (uint64_t) g.n_kv * ::mm3::k::kv_code_bytes(kKvFmt));
        part("v_scale", (uint64_t) g.n_kv * ::mm3::k::kv_scale_bytes(kKvFmt));
        part("index", (uint64_t) g.ix_dim * 2, Tier::vram);
    }
    pl.notes.push_back("experts past the cards' slots: a pinned pool in RAM and the CPU lane, then the model's files");
    pl.notes.push_back("prompt chunk " + std::to_string(T) + " tokens, " + std::to_string(slots) + " staging slots a card");
    s.placement = pl;
    return s;
}

// (ARCH 3: total - an unreadable pack gives a placement that says why; bind() fails on the same words)
inline ModelSpec describe_config(const ModelConfig& cfg) {
    std::string err;
    if (const auto s = read_shape(cfg.pack, err)) return describe(*s, cfg);
    ModelSpec e = empty_spec();
    e.placement = Placement{};
    e.placement->notes.push_back("mm3: " + err);
    return e;
}

// ---- one conversation's parts (ModelSpec::state's order) as the engine's per-layer caches, for a call that writes
// positions [pos, cells): [0, split) in host memory, [split, cells) in VRAM, every pointer position 0's.
inline bool layer_caches(const ModelSpec& s, const KvView& kv, int64_t pos, int64_t cells, std::vector<::mm3::HostKv>& out,
                         std::string& err) {
    if (kv.parts.size() != s.state.size()) {
        err = "mm3: " + std::to_string(kv.parts.size()) + " state parts, not the declared " + std::to_string(s.state.size());
        return false;
    }
    out.assign((size_t) s.info.layers, {});
    const int64_t split = s.state.empty() ? 0 : kv.parts[0].split;
    if (split > pos) {
        err = "mm3: position " + std::to_string(pos) + " is below the K/V window (" + std::to_string(split) + ")";
        return false;
    }
    for (size_t i = 0; i < s.state.size(); ++i) {
        const StatePart& p = s.state[i];
        const PartView& v = kv.parts[i];
        const int64_t sp = p.tiers == Tier::both ? split : 0;
        if (v.split != sp || v.vram.base == nullptr || sp + v.vram.cells < cells || v.vram.dev != p.dev ||
            (sp > 0 && (v.host.base == nullptr || v.host.cells < sp))) {
            err = "mm3: part " + p.name + " does not hold positions 0-" + std::to_string(cells - 1) + " on card " + std::to_string(p.dev);
            return false;
        }
        const uint64_t row = p.bytes_per_cell / (uint64_t) p.blocks;
        const uint64_t run = row * (uint64_t) v.vram.cells, hrun = row * (uint64_t) v.host.cells;
        for (int b = 0; b < p.blocks; ++b) {
            uint8_t* at = (uint8_t*) ((uintptr_t) v.vram.base + (uint64_t) b * run - (uint64_t) sp * row);
            uint8_t* old = sp > 0 ? (uint8_t*) v.host.base + (uint64_t) b * hrun : nullptr;
            ::mm3::HostKv& h = out[(size_t) (p.layers.begin + b)];
            h.split = (int) split;
            switch (i % kParts) {
                case 0: h.kc = at, h.hkc = old; break;
                case 1: h.ks = at, h.hks = old; break;
                case 2: h.vc = at, h.hvc = old; break;
                case 3: h.vs = at, h.hvs = old; break;
                default: h.ic = (uint16_t*) at; break;
            }
        }
    }
    return true;
}

}  // namespace saguaro::model::mm3
