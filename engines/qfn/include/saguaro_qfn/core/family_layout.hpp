// include/saguaro_qfn/core/family_layout.hpp - per model family: the geometry read from a GGUF's metadata, and the
// tensor layout table (every tensor of a layer, by name and GGUF shape) checked against a model file's directory.
//
// Header-only and GPU-free: the engine, the tools and the unit tests (tests/core/model_family_test.cpp) share it.
//
//   * geometry_from_gguf: fills core::ModelGeometry from "<arch>.*" keys.  For qwen4exp the keys a file does not
//     carry keep Flash-Next's values (the struct defaults, which every published qwen4exp file matches); for
//     qwen35moe every key is required (check_architecture_qwen35moe).
//   * compiled_geometry_mismatch: the first field where a geometry differs from the shapes this engine's kernels
//     are built for (the expert count and top-k are run-time values and are not compared).
//   * layer_tensors / global_tensors: the layout tables.  Names are GGUF names (blk.N.<suffix>), shapes are in
//     GGUF order (dim 0 contiguous), as tools/gguf_reader.py prints them.
//   * check_gguf_layout: every table entry present with its shape, inside its file, of a type with a known block
//     size; and, for a family whose table is complete (qwen35moe), no blk.* tensor the table does not name.
#pragma once

#include "saguaro_qfn/artifact/gguf_reader.hpp"
#include "saguaro_qfn/artifact/model_family.hpp"
#include "saguaro_qfn/core/geometry.hpp"

#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace strata::core {

/// Fills `g` (and `top_k`, the experts per token) from the metadata shard `meta`.  False with `err` when the
/// architecture guard refuses the file or a key has an impossible value.  `compiled_guard` false (the runtime
/// driver, core/geometry_table.hpp): a qwen4exp file of any shape is read, only the family name is checked.
inline bool geometry_from_gguf(const strata::GgufFile& meta, ModelGeometry& g, int64_t& top_k, std::string& err,
                               bool compiled_guard = true) {
    const strata::ModelFamily family = strata::model_family(meta);
    if (compiled_guard || family == strata::ModelFamily::Qwen35Moe) err = strata::check_architecture(meta);
    else if (family != strata::ModelFamily::Qwen4Exp) err = strata::check_architecture(meta);   // names the arch
    if (!err.empty()) return false;
    const std::string p = std::string(strata::model_family_arch(family)) + ".";
    g = ModelGeometry{};
    g.family = family;
    // a key the file carries replaces the default; `required` keys were checked present by the guard
    auto num = [&](const char* key, int64_t& dst) {
        if (const strata::MetaValue* v = meta.get(p + key))
            if (v->is_num()) dst = (int64_t) v->u;
    };
    int64_t block_count = g.n_layers, key_length = g.head_dim, value_length = -1;
    num("block_count", block_count);
    num("embedding_length", g.n_embd);
    num("attention.head_count", g.n_head);
    num("attention.head_count_kv", g.n_head_kv);
    num("attention.key_length", key_length);
    num("attention.value_length", value_length);
    num("expert_count", g.n_expert);
    top_k = 10;
    num("expert_used_count", top_k);
    g.n_expert_used = top_k;
    num("expert_feed_forward_length", g.n_ff);
    num("expert_shared_feed_forward_length", g.n_ff_shexp);
    num("ssm.conv_kernel", g.ssm_d_conv);
    num("ssm.state_size", g.ssm_state_size);
    num("ssm.group_count", g.ssm_k_heads);
    num("ssm.time_step_rank", g.ssm_v_heads);
    num("ssm.inner_size", g.ssm_value_dim);
    num("full_attention_interval", g.qsa_interval);
    g.head_dim = key_length;
    if (family == strata::ModelFamily::Qwen35Moe) {
        num("nextn_predict_layers", g.n_mtp_layers);
        g.hc = g.hc_lr = 0;                 // a plain pre-norm residual
        g.idx_q_heads = g.idx_key_dim = 0;  // dense attention, no sparse indexer
    } else {
        num("hyper_connection.count", g.hc);
        num("hyper_connection.low_rank", g.hc_lr);
        num("attention.indexer.head_count", g.idx_q_heads);
        num("attention.indexer.key_length", g.idx_key_dim);
        // an in-file NextN block (CYBER-FROST: blk.48, block_count 49) is not the trunk and is not run (the drafter
        // comes from its own folder, --mtp): it leaves the layer count only
        int64_t nextn = 0;
        num("nextn_predict_layers", nextn);
        if (nextn > 0 && nextn < block_count) block_count -= nextn;
        // Qwen4 (PR 33626): no experts means a dense SwiGLU FFN of feed_forward_length (a per-layer list must agree)
        const strata::MetaValue* ec = meta.get(p + "expert_count");
        const strata::MetaValue* ff = meta.get(p + "feed_forward_length");
        if ((ec == nullptr || (ec->is_num() && ec->u == 0)) && ff != nullptr) {
            int64_t w = 0;
            if (ff->is_num()) w = (int64_t) ff->u;
            else if (ff->type == strata::MetaType::ARRAY && !ff->items.empty()) {
                w = (int64_t) ff->items[0].u;
                for (const strata::MetaValue& it : ff->items)
                    if ((int64_t) it.u != w) w = -1;
            }
            if (w <= 0) {
                err = meta.path() + ": " + p + "feed_forward_length differs between layers (one FFN width is supported)";
                return false;
            }
            g.n_expert = 0;
            g.n_expert_used = top_k = 0;
            g.n_ff = g.n_ff_shexp = w;
        }
        num("rope.dimension_count", g.n_rot);
        num("attention.indexer.top_k", g.idx_top_k);
        if (const strata::MetaValue* v = meta.get(p + "attention.layer_norm_rms_epsilon"); v && v->is_num())
            g.rms_eps = v->num();
        if (const strata::MetaValue* v = meta.get(p + "expert_weights_scale"); v && v->is_num() && v->num() > 0)
            g.expert_weights_scale = v->num();
        const strata::MetaValue* pl = meta.get(p + "ple.layers");
        g.n_ple_layers = pl == nullptr ? 0 : pl->type == strata::MetaType::ARRAY ? (int64_t) pl->count : 1;
        if (pl && pl->type == strata::MetaType::ARRAY && !pl->items.empty()) g.ple_layer = (int64_t) pl->items[0].u;
        num("ple.ngram_size", g.ple_ngram);
        num("ple.heads_per_ngram", g.ple_heads_per_ngram);
        num("ple.conv_kernel", g.ple_conv);
        num("embedding_length_per_layer_input", g.ple_dim);
        num("ple.eos_token_id", g.ple_eos);
        // the pooling block: the non-zero compress_ratios entries (the trunk's; all equal), each on an attention layer
        if (const strata::MetaValue* v = meta.get(p + "attention.compress_ratios");
            v && v->type == strata::MetaType::ARRAY && v->items.size() >= (size_t) (block_count - g.n_mtp_layers)) {
            const int64_t trunk = block_count - g.n_mtp_layers;
            int64_t r = 0, iv = g.qsa_interval;
            num("full_attention_interval", iv);
            for (int64_t l = 0; l < trunk; ++l) {
                const int64_t x = (int64_t) v->items[(size_t) l].u;
                if (x == 0) continue;
                if ((r != 0 && x != r) || iv < 2 || l % iv != iv - 1) r = -1;
                if (r >= 0) r = x;
                if (r < 0) break;
            }
            if (r < 0) {
                err = meta.path() + ": " + p + "attention.compress_ratios is not one pooling block on every "
                      "full_attention_interval-th layer (an irregular layer_types list is not supported)";
                return false;
            }
            if (r > 0) g.idx_block = r;
        }
    }
    g.n_layers = block_count - g.n_mtp_layers;
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (const strata::MetaValue* v = meta.get("tokenizer.ggml.tokens"))
        if (v->type == strata::MetaType::ARRAY && v->count > 0) g.n_vocab = (int64_t) v->count;

    char buf[256];
    auto bad = [&](const char* what) {
        std::snprintf(buf, sizeof buf, "%s: %s", meta.path().c_str(), what);
        err = buf;
        return false;
    };
    const bool moe_ok = g.is_dense() ? top_k == 0 : (g.n_expert > 0 && top_k > 0 && top_k <= g.n_expert);
    if (g.n_layers <= 0 || g.n_embd <= 0 || g.n_head <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 || !moe_ok ||
        g.n_ff <= 0 || g.ssm_state_size <= 0 || g.ssm_k_heads <= 0 || g.ssm_v_heads <= 0 || g.ssm_d_conv <= 0 ||
        g.qsa_interval < 2)
        return bad("a geometry key is zero or out of range");
    if (value_length >= 0 && value_length != key_length) return bad("attention.key_length != attention.value_length");
    if (g.ssm_value_dim != g.ssm_state_size * g.ssm_v_heads) return bad("ssm.inner_size != ssm.state_size * ssm.time_step_rank");
    if (g.ssm_v_heads % g.ssm_k_heads) return bad("ssm.time_step_rank is not a multiple of ssm.group_count");
    if (g.n_head % g.n_head_kv) return bad("attention.head_count is not a multiple of attention.head_count_kv");
    if (g.n_layers % g.qsa_interval) return bad("the layer count is not a multiple of full_attention_interval");
    return true;
}

/// The first geometry field that differs from the shapes this engine's kernels are built for (ModelGeometry's
/// defaults, Flash-Next's), as "<what> is <got>, this engine's kernels are built for <want>"; empty when none.
/// n_expert and top-k are run-time sizes (the Coder ships 256 experts) and n_vocab is the embedding's business.
inline std::string compiled_geometry_mismatch(const ModelGeometry& g) {
    ModelGeometry c = kCompiledGeometry;
    // the second compiled indexer (Qwen4: 256 wide; the wide scorer takes 4 / 8 / 16 heads): the first pair as the default
    if (compiled_indexer_ok(g.idx_key_dim, g.idx_q_heads)) {
        c.idx_key_dim = g.idx_key_dim;
        c.idx_q_heads = g.idx_q_heads;
    }
    if (g.is_dense()) return "the model is dense (no experts), this engine's kernels are built for a MoE";
    // the prompt and verify paths fix top-K over at most NE experts (prefill.cpp K / NE, verify.cpp ss.k == geo::kTopK)
    if (g.family == c.family && (g.n_expert_used != geo::kTopK || g.n_expert > geo::kNE)) {
        char buf[200];
        std::snprintf(buf, sizeof buf, "expert_used_count is %lld of %lld experts, this engine's prompt and verify paths take "
                      "%d of at most %d", (long long) g.n_expert_used, (long long) g.n_expert, geo::kTopK, geo::kNE);
        return buf;
    }
    if (g.family != c.family)
        return std::string("the model is ") + strata::model_family_title(g.family) + ", this engine's kernels are built "
               "for " + strata::model_family_title(c.family);
    struct F {
        const char* what;
        int64_t got, want;
    };
    const F fields[] = {
        {"embedding_length", g.n_embd, c.n_embd},
        {"the layer count", g.n_layers, c.n_layers},
        {"full_attention_interval", g.qsa_interval, c.qsa_interval},
        {"ssm.state_size", g.ssm_state_size, c.ssm_state_size},
        {"ssm.group_count", g.ssm_k_heads, c.ssm_k_heads},
        {"ssm.time_step_rank", g.ssm_v_heads, c.ssm_v_heads},
        {"ssm.conv_kernel", g.ssm_d_conv, c.ssm_d_conv},
        {"the GDN conv channels", g.ssm_conv_channels, c.ssm_conv_channels},
        {"ssm.inner_size", g.ssm_value_dim, c.ssm_value_dim},
        {"attention.head_count", g.n_head, c.n_head},
        {"attention.head_count_kv", g.n_head_kv, c.n_head_kv},
        {"attention.key_length", g.head_dim, c.head_dim},
        {"attention.indexer.head_count", g.idx_q_heads, c.idx_q_heads},
        {"attention.indexer.key_length", g.idx_key_dim, c.idx_key_dim},
        {"hyper_connection.count", g.hc, c.hc},
        {"hyper_connection.low_rank", g.hc_lr, c.hc_lr},
        {"expert_feed_forward_length", g.n_ff, c.n_ff},
        {"expert_shared_feed_forward_length", g.n_ff_shexp, c.n_ff_shexp},
        {"the in-file MTP layers", g.n_mtp_layers, c.n_mtp_layers},
        {"rope.dimension_count", g.n_rot, c.n_rot},
        {"the pooling block (attention.compress_ratios)", g.idx_block, c.idx_block},
        {"attention.indexer.top_k", g.idx_top_k, c.idx_top_k},
    };
    if (g.n_ple_layers > 0) {   // the PLE structure kernels/ngram.hpp fixes (the hash constants are read from the file)
        const F pf[] = {{"ple.layers[0]", g.ple_layer, c.ple_layer}, {"ple.ngram_size", g.ple_ngram, c.ple_ngram},
                        {"ple.heads_per_ngram", g.ple_heads_per_ngram, c.ple_heads_per_ngram},
                        {"ple.conv_kernel", g.ple_conv, c.ple_conv}, {"embedding_length_per_layer_input", g.ple_dim, c.ple_dim},
                        {"ple.eos_token_id", g.ple_eos, c.ple_eos}, {"the PLE layer count", g.n_ple_layers, 1}};
        for (const F& f : pf)
            if (f.got != f.want) {
                char buf[256];
                std::snprintf(buf, sizeof buf, "%s is %lld, this engine's PLE kernels are built for %lld", f.what,
                              (long long) f.got, (long long) f.want);
                return buf;
            }
    }
    for (const F& f : fields)
        if (f.got != f.want) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s is %lld, this engine's kernels are built for %lld", f.what,
                          (long long) f.got, (long long) f.want);
            return buf;
        }
    return {};
}

enum class LayerKind { Gdn, Attention, Mtp };

inline LayerKind layer_kind(const ModelGeometry& g, int64_t layer) {
    if (layer >= g.n_layers) return LayerKind::Mtp;
    return is_qsa_layer(g, layer) ? LayerKind::Attention : LayerKind::Gdn;
}

/// One tensor of the layout table: its name (a blk.N. suffix for a layer's, the full name for a global one) and
/// its GGUF shape.
struct TensorWant {
    std::string name;
    std::vector<int64_t> shape;
};

/// Every tensor of layer `layer` (kind from `layer_kind`), by family.
inline std::vector<TensorWant> layer_tensors(const ModelGeometry& g, int64_t layer) {
    const LayerKind kind = layer_kind(g, layer);
    const int64_t N = g.n_embd, NE = g.n_expert, FF = g.n_ff, FS = g.n_ff_shexp;
    std::vector<TensorWant> t;
    auto add = [&](const char* s, std::vector<int64_t> shape) { t.push_back({s, std::move(shape)}); };
    if (g.is_dense()) {
        // Qwen4 dense: a plain SwiGLU FFN (llama.cpp's build_ffn SILU PAR), no router
        add("ffn_gate.weight", {N, FF});
        add("ffn_up.weight", {N, FF});
        add("ffn_down.weight", {FF, N});
    } else {
        // MoE, every layer (the MTP block's too)
        add("ffn_gate_inp.weight", {N, NE});
        add("ffn_gate_inp_shexp.weight", {N});
        add("ffn_gate_shexp.weight", {N, FS});
        add("ffn_up_shexp.weight", {N, FS});
        add("ffn_down_shexp.weight", {FS, N});
        add("ffn_gate_exps.weight", {N, FF, NE});
        add("ffn_up_exps.weight", {N, FF, NE});
        add("ffn_down_exps.weight", {FF, N, NE});
    }
    if (g.has_hyper_connections()) {
        // gated residual (Flash-Next): `gr_read` transposes, so the file's orientation is [hc_dim, hc_lr] / [hc_lr, hc_dim]
        const int64_t H = g.hc_dim();
        add("hc_attn_down.weight", {H, g.hc_lr});
        add("hc_attn_up.weight", {g.hc_lr, H});
        add("hc_attn_inject.weight", {H, g.hc});
        add("hc_attn_norm.weight", {H});
        add("hc_ffn_down.weight", {H, g.hc_lr});
        add("hc_ffn_up.weight", {g.hc_lr, H});
        add("hc_ffn_inject.weight", {H, g.hc});
        add("hc_ffn_norm.weight", {H});
    } else {
        // plain pre-norm residual (qwen35moe): x += mixer(rms(x)); x += moe(rms(x))
        add("attn_norm.weight", {N});
        add("post_attention_norm.weight", {N});
    }
    if (kind == LayerKind::Gdn) {
        add("attn_qkv.weight", {N, g.ssm_conv_channels});
        add("attn_gate.weight", {N, g.ssm_value_dim});
        add("ssm_out.weight", {g.ssm_value_dim, N});
        add("ssm_conv1d.weight", {g.ssm_d_conv, g.ssm_conv_channels});
        add("ssm_alpha.weight", {N, g.ssm_v_heads});
        add("ssm_beta.weight", {N, g.ssm_v_heads});
        add("ssm_a", {g.ssm_v_heads});
        add("ssm_dt.bias", {g.ssm_v_heads});
        add("ssm_norm.weight", {g.ssm_state_size});
    } else {
        // attention (query + output gate in attn_q), also the MTP block's
        add("attn_q.weight", {N, 2 * g.n_head * g.head_dim});
        add("attn_k.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_v.weight", {N, g.n_head_kv * g.head_dim});
        add("attn_output.weight", {g.n_head * g.head_dim, N});
        add("attn_q_norm.weight", {g.head_dim});
        add("attn_k_norm.weight", {g.head_dim});
        if (g.has_indexer() && kind == LayerKind::Attention) {
            // `q_proj` is the QUERY count, `k_proj` the KEY width (round 194: they are different numbers)
            add("indexer.q_proj.weight", {N, g.idx_q_heads * g.idx_key_dim});
            add("indexer.k_proj.weight", {N, g.idx_key_dim});
            add("indexer.q_norm.weight", {g.idx_key_dim});
            add("indexer.k_norm.weight", {g.idx_key_dim});
        }
    }
    if (kind == LayerKind::Mtp) {
        // the GGUF-native MTP block: eh_proj over concat(enorm(embedding), hnorm(hidden))
        add("nextn.eh_proj.weight", {2 * N, N});
        add("nextn.enorm.weight", {N});
        add("nextn.hnorm.weight", {N});
        add("nextn.shared_head_norm.weight", {N});
    }
    return t;
}

/// The tensors outside the layers, by family.  (Flash-Next's output_norm, PLE and n-gram tables are not listed:
/// the published files place them differently, and their loaders check them.)
inline std::vector<TensorWant> global_tensors(const ModelGeometry& g) {
    std::vector<TensorWant> t;
    t.push_back({"token_embd.weight", {g.n_embd, g.n_vocab}});
    t.push_back({"output.weight", {g.n_embd, g.n_vocab}});
    if (g.has_hyper_connections()) {
        t.push_back({"output_hc_down.weight", {g.hc_dim(), g.hc_lr}});
        t.push_back({"output_hc_up.weight", {g.hc_lr, g.hc_dim()}});
        t.push_back({"output_hc_norm.weight", {g.hc_dim()}});
    } else {
        t.push_back({"output_norm.weight", {g.n_embd}});
    }
    return t;
}

/// Whether the family's table names every blk.* tensor its files carry (then an unnamed one is an error).
inline bool layout_table_complete(const ModelGeometry& g) { return g.family == strata::ModelFamily::Qwen35Moe; }

/// Checks the model `m` (all shards) against the layout table of `g`.  `checked` counts the tensors found.
inline bool check_gguf_layout(const strata::GgufModel& m, const ModelGeometry& g, std::string& err,
                              size_t* checked = nullptr) {
    std::set<std::string> named;
    size_t n = 0;
    auto check = [&](const std::string& name, const std::vector<int64_t>& shape) {
        named.insert(name);
        size_t s = 0;
        const strata::TensorInfo* t = m.find(name, &s);
        if (!t) {
            // llama.cpp's merged forms (Unsloth's Qwen4 files): [a | b] rows in one tensor of the same input width
            static const char* const merged[][3] = {
                {"hc_attn_down.weight", "hc_attn_inject.weight", "hc_attn_down_inject.weight"},
                {"hc_ffn_down.weight", "hc_ffn_inject.weight", "hc_ffn_down_inject.weight"},
                {"attn_qkv.weight", "attn_gate.weight", "attn_qkv_gate.weight"},
                {"ssm_beta.weight", "ssm_alpha.weight", "ssm_beta_alpha.weight"}};
            for (const auto& mg : merged)
                for (int k = 0; k < 2; ++k) {
                    const std::string part = mg[k];
                    if (name.size() <= part.size() || name.compare(name.size() - part.size(), part.size(), part) != 0) continue;
                    const std::string mname = name.substr(0, name.size() - part.size()) + mg[2];
                    const strata::TensorInfo* mt = m.find(mname, &s);
                    if (mt && !mt->shape.empty() && !shape.empty() && mt->shape[0] == (uint64_t) shape[0]) {
                        named.insert(mname);
                        ++n;
                        return true;
                    }
                }
            err = "missing " + name;
            return false;
        }
        bool same = t->shape.size() == shape.size();
        for (size_t i = 0; same && i < shape.size(); ++i) same = t->shape[i] == (uint64_t) shape[i];
        if (!same) {
            std::string got, want;
            for (uint64_t d : t->shape) got += (got.empty() ? "" : ", ") + std::to_string(d);
            for (int64_t d : shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
            err = name + " is [" + got + "], the " + strata::model_family_title(g.family) + " layout wants [" + want + "]";
            return false;
        }
        if (!m.in_bounds(*t, s)) {
            err = name + " (" + t->type_name() + ") has no known size inside " + m.shard(s).path();
            return false;
        }
        ++n;
        return true;
    };
    for (const TensorWant& w : global_tensors(g))
        if (!check(w.name, w.shape)) return false;
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
        for (const TensorWant& w : layer_tensors(g, l))
            if (!check("blk." + std::to_string(l) + "." + w.name, w.shape)) return false;
    if (layout_table_complete(g)) {
        for (size_t s = 0; s < m.size(); ++s)
            for (const strata::TensorInfo& t : m.shard(s).tensors())
                if (!named.count(t.name)) {
                    err = t.name + " is not in the " + std::string(strata::model_family_title(g.family)) + " layout";
                    return false;
                }
    }
    if (checked) *checked = n;
    return true;
}

}  // namespace strata::core
