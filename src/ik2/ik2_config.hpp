// src/ik2/ik2_config.hpp - an inkling2 / inkling2_loop GGUF's configuration (moved from metal/ik2_metal_engine.hpp): read
// by the Metal engine and by the model host's family (models/ik2). No device.
#pragma once

#include "metal/model_file.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace ik2 {
namespace metal {

struct Ik2Config {
    int n_layer = 0, C = 0, H = 0, KV = 0, D = 0, E = 0, K = 0, F = 0;
    int window = 0, d_rel = 0, extent = 0, extent_swa = 0, block = 0, n_vocab = 0, n_rows = 0;
    float eps = 0, route_scale = 0, qk_clip = 0, rel_clip = 0, alpha = 0, n_floor = 0;
    float gate_cap = 0, up_cap = 0, logit_cap = 0;
    int n_visit = 0, n_pass = 1, core0 = 0, core1 = 0, rank = 0;
    std::vector<char> sliding;   // per layer
};

// master (inkling2_loop) keys under both layouts, as ik2_main.cu:11500 reads them
inline bool parse_config(const ModelFile& f, Ik2Config& c, std::string& err) {
    const ModelValue* arch = f.get("general.architecture");
    const bool ml = arch && arch->str == "inkling2_loop";
    if (!arch) { err = "no general.architecture"; return false; }
    if (!ml && arch->str != "inkling2") { err = "architecture is not inkling2 / inkling2_loop: " + arch->str; return false; }
    const std::string a = ml ? "inkling2_loop." : "inkling2.";
    auto key = [&](const char* k1, const char* k2 = nullptr) -> double {
        const ModelValue* v = f.get(a + k1);
        if (!v && k2) v = f.get(a + k2);
        return v ? (v->is_array() ? (v->items.empty() ? 0.0 : v->items[0].num) : v->num) : 0.0 / 0.0;
    };
    auto req = [&](double& into, const char* what) -> bool {
        if (std::isnan(into)) { err = "no metadata key " + a + what; return false; }
        return true;
    };
    double v;
    v = key("block_count");             if (!req(v, "block_count")) return false; c.n_visit = (int) v;
    v = key("embedding_length");        if (!req(v, "embedding_length")) return false; c.C = (int) v;
    v = key("attention.head_count");    if (!req(v, "attention.head_count")) return false; c.H = (int) v;
    v = key("attention.head_count_kv"); if (!req(v, "attention.head_count_kv")) return false; c.KV = (int) v;
    v = key("attention.key_length");    if (!req(v, "attention.key_length")) return false; c.D = (int) v;
    v = key("expert_count");            if (!req(v, "expert_count")) return false; c.E = (int) v;
    v = key("expert_used_count");       if (!req(v, "expert_used_count")) return false; c.K = (int) v;
    v = key("expert_feed_forward_length"); if (!req(v, "expert_feed_forward_length")) return false; c.F = (int) v;
    v = key("attention.sliding_window"); if (!req(v, "attention.sliding_window")) return false; c.window = (int) v;
    v = key("d_rel", "attention.relative_length"); if (!req(v, "d_rel")) return false; c.d_rel = (int) v;
    v = key("rel_extent", "attention.relative_extent"); if (!req(v, "rel_extent")) return false; c.extent = (int) v;
    c.extent_swa = f.get(a + "rel_extent_swa") ? (int) key("rel_extent_swa") : c.window;
    v = key("attn_res.block_size");     if (!req(v, "attn_res.block_size")) return false; c.block = (int) v;
    v = key("unpadded_vocab_size", "vocab_size_unpadded"); if (!req(v, "vocab_size_unpadded")) return false; c.n_vocab = (int) v;
    v = key("attention.layer_norm_rms_epsilon"); if (!req(v, "layer_norm_rms_epsilon")) return false; c.eps = (float) v;
    v = key("expert_weights_scale");    if (!req(v, "expert_weights_scale")) return false; c.route_scale = (float) v;
    v = key("qk_clip_threshold", "attention.qk_clip"); if (!req(v, "qk_clip_threshold")) return false; c.qk_clip = (float) v;
    v = key("rel_clip_threshold", "attention.relative_clip"); if (!req(v, "rel_clip_threshold")) return false; c.rel_clip = (float) v;
    v = key("log_scaling_alpha", "attention.log_scale_alpha"); if (!req(v, "log_scaling_alpha")) return false; c.alpha = (float) v;
    v = key("log_scaling_n_floor", "attention.log_scale_floor"); if (!req(v, "log_scaling_n_floor")) return false; c.n_floor = (float) v;
    v = key("mlp_gate_softcap", "activation.situ_beta"); if (!req(v, "mlp_gate_softcap")) return false; c.gate_cap = (float) v;
    v = key("mlp_up_softcap", "activation.situ_linear_beta"); if (!req(v, "mlp_up_softcap")) return false; c.up_cap = (float) v;
    v = key("final_logit_softcapping"); if (!req(v, "final_logit_softcapping")) return false; c.logit_cap = (float) v;
    if (f.get(a + "num_loops") || f.get(a + "loop.count")) c.n_pass = (int) key("num_loops", "loop.count");
    if (c.n_pass > 1) {
        v = key("loop.core_start", "loop.start"); if (!req(v, "loop.core_start")) return false; c.core0 = (int) v;
        v = key("loop.core_end", "loop.end");     if (!req(v, "loop.core_end")) return false; c.core1 = (int) v;
        v = key("loop.gate_rank");                if (!req(v, "loop.gate_rank")) return false; c.rank = (int) v;
        if (ml) {
            const ModelValue* var = f.get(a + "loop.varying");
            if (var && var->num != 0) { err = "the looped core varies from pass to pass: not read"; return false; }
            c.n_visit += (c.n_pass - 1) * (c.core1 - c.core0);
        }
        if (c.core0 <= 0 || c.core1 <= c.core0 || c.core0 % c.block || (c.core1 - c.core0) % c.block || c.rank <= 0) {
            err = "the looped core must start after the first block and span whole blocks";
            return false;
        }
    }
    const int n_core = c.core1 - c.core0;
    c.n_layer = c.n_visit - (c.n_pass - 1) * n_core;
    {   // the sliding pattern: master writes a layer's, PR #32187 a visit's
        const ModelValue* sp = f.get(a + "attention.sliding_window_pattern");
        if (!sp || !sp->is_array()) { err = "no sliding_window_pattern array"; return false; }
        const bool by_layer = ml && (int) sp->items.size() == c.n_layer;
        if (!by_layer && (int) sp->items.size() != c.n_visit) { err = "sliding_window_pattern length"; return false; }
        c.sliding.resize((size_t) c.n_layer);
        for (int l = 0; l < c.n_layer; ++l) {
            const int vi = by_layer ? l : (l < c.core1 ? l : l + (c.n_pass - 1) * n_core);
            c.sliding[(size_t) l] = sp->items[(size_t) vi].num != 0;
        }
    }
    if (c.C <= 0 || c.H <= 0 || c.KV <= 0 || c.D <= 0 || c.H % c.KV || c.E <= 0 || c.K > c.E || c.F <= 0 ||
        c.block <= 0 || c.n_layer <= 0 || c.n_visit < c.n_layer) {
        err = "the config's shapes do not fit this engine";
        return false;
    }
    return true;
}

}  // namespace metal
}  // namespace ik2
