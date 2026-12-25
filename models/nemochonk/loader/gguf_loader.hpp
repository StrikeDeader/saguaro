// models/nemochonk/loader/gguf_loader.hpp - N0.2: the family's GGUF loader, describe() and the sidecar
// expert index. Header-only, CPU-only, no runtime dependency (the N0 rule): the GGUF read is maya_artifact's
// header-only reader, the two name maps and the geometry mirror tools/nemochonk/{names,geometry}.py, and the
// ModelSpec mirrors ARCH 3's struct and the plan's section 7. Published quantizations are supported as
// offered (no requantizing): MXFP4 / IQ3_S / IQ2-class experts x BF16 / Q8_0 dense; "IQ2_M" is the plan's
// estimate type (2.75 bits, include/saguaro/kernels/glmd_batch.hpp:95) for the sizing rows the tree cannot
// read from a file yet. Errors are std::runtime_error with the key / tensor / id that failed.
//
// F2 (ref/PLAN-nemochonk.md 7F row F2, the Flash geometry in the loader): the per-block hparam lists
// (head_count_kv / feed_forward_length / expert_feed_forward_length) are kept as the file wrote them and
// describe() emits them with the block roles; the expert types are read per block and per half - the
// sidecar expert index sizes each block's up and down stride with its own type (the Q2_K file's up-MXFP4
// / down-Q2_K pair, the Xylolabs step-ups, Q3_K_XL's bumped blocks; the Mac review's S9: one expert
// quant for all blocks with up == down stride is gone); the three MTP topologies are told apart (none /
// embedded / sidecar - a file that declares an MTP block but carries none of its tensors loads, the
// missing tensors ride the separate MTP file); the licence keys are recorded as present or absent (only
// ggml-org's headers carry them, plan section 2); and a tensor the name maps know but whose shape the
// file does not match (magnitudedev's small BF16 output.weight, NR12) is recorded unresolved and
// warned about, never refused (D-041), taking no part in the sizing.
#pragma once

#include "saguaro/artifact/gguf_reader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nemochonk::loader {

inline int64_t prod(const std::vector<int64_t>& v) {
    int64_t n = 1;
    for (auto d : v) n *= d;
    return n;
}
inline std::vector<uint64_t> strip_ones(std::vector<uint64_t> s) {
    while (s.size() > 1 && s.back() == 1) s.pop_back();
    return s;
}
inline bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && std::memcmp(s.data() + s.size() - n, suffix, n) == 0;
}

// The family's MXFP4 (39: one E8M0 scale + 16 bytes of 4-bit values, 32 values a block - ggml's
// block_mxfp4) is absent from the maya reader's block_geometry table; the geometry is ggml's. So is
// IQ1_S (19: 256 values a 50-byte block - the same figure moe/moe_types.hpp's kBytesPerBlockIQ1_S,
// ref/fixture.hpp and tools/nemochonk/gguf.py's BLOCK table carry); the Xylolabs IQ1_S file needs it.
inline bool block_geometry_ext(uint32_t t, int& elems, int& bytes) {
    if (t == 39) {
        elems = 32;
        bytes = 17;
        return true;
    }
    if (t == 19) {
        elems = 256;
        bytes = 50;
        return true;
    }
    return maya::block_geometry(t, elems, bytes);
}

// ---- quantization types. be/bb from the tree's ggml block table (maya::block_geometry); the estimate
// type has no block geometry and sizes by bytes per weight.
struct Quant {
    std::string name;
    int be = 0, bb = 0;
    double bytes_per_weight = 0;
    bool estimate = false;
    bool known() const { return estimate || (be > 0 && bb > 0); }
    // whole blocks only; 0 when the element count does not divide into blocks
    uint64_t bytes(uint64_t elements) const {
        if (estimate) return (uint64_t)std::llround((double)elements * bytes_per_weight);
        if (be <= 0 || elements % (uint64_t)be) return 0;
        return elements / (uint64_t)be * (uint64_t)bb;
    }
    double bytes_per_element() const { return estimate ? bytes_per_weight : (double)bb / (double)be; }
};

inline Quant quant_for(const std::string& name) {
    Quant q;
    q.name = name;
    if (name == "IQ2_M") {   // the plan's IQ2_M-class estimate; the file's own tensor type is read when one is placed
        q.estimate = true;
        q.bytes_per_weight = 0.34375;
        return q;
    }
    for (uint32_t t = 0; t < 256; ++t) {
        const char* n = maya::ggml_type_name(t);
        if (n && n[0] != '?' && name == n) {
            int be = 0, bb = 0;
            if (block_geometry_ext(t, be, bb)) {
                q.be = be;
                q.bb = bb;
            }
            return q;
        }
    }
    throw std::runtime_error("unknown quant type '" + name + "'");
}

// ---- geometry (mirror of tools/nemochonk/geometry.py)
struct Block {
    int index = 0;
    char mixer = 'g';   // 'g' GDP, 'd' DSA sparse attention
    char ffn = 'n';     // 'n' none, 'd' dense, 'm' MoE
    std::vector<int> sublayers;   // the release's layers.N indices this block covers (the MTP block: empty)
    bool mtp = false;
};

struct Geometry {
    int64_t dim = 0, head_dim = 0, hidden_dim = 0, n_heads = 0, n_kv_heads = 0;
    int64_t vocab_size = 0, context = 0;
    double norm_eps = 0, idx_norm_eps = 0;
    int64_t idx_topk = 0, idx_heads = 0, idx_dim = 0;                                // DSA lightning indexer
    int64_t n_experts = 0, topk = 0, expert_hidden = 0, n_shared = 0, latent = 0;    // MoE
    double routed_scale = 0;
    bool renorm_normalized = false;
    std::string router_bias_space;
    int64_t gdp_qk_heads = 0, gdp_v_heads = 0, gdp_qk_dim = 0, gdp_v_dim = 0, conv_kernel = 0;   // GDP
    double decay_min = 0;
    bool has_decay_min = false;
    int num_householder = 3;          // params.json constants the GGUF does not carry (the review's N2)
    double relu2_clamp_scale = 16;
    int n_stream = 3;
    bool has_mtp = false;
    std::string name;
    std::vector<Block> blocks;
    // the file's per-block hparam arrays as written (F2): head_count_kv / feed_forward_length /
    // expert_feed_forward_length, one entry per block; describe() emits them with the block roles
    std::vector<int64_t> kv_arr, ff_arr, fe_arr;

    int n_trunk() const { return (int)blocks.size() - (has_mtp ? 1 : 0); }
    int count_mixer(char v) const {
        int n = 0;
        for (const auto& b : blocks)
            if (!b.mtp && b.mixer == v) ++n;
        return n;
    }
    int count_ffn(char v) const {
        int n = 0;
        for (const auto& b : blocks)
            if (!b.mtp && b.ffn == v) ++n;
        return n;
    }
    int n_gdp() const { return count_mixer('g'); }
    int n_dsa() const { return count_mixer('d'); }
    int n_moe() const { return count_ffn('m'); }
    int n_dense() const { return count_ffn('d'); }
    // conv channels per layer: d + r * (d + v) per head (names.py's conv1d shape)
    int64_t gdp_channels() const {
        return gdp_qk_heads * (gdp_qk_dim * (1 + num_householder) + num_householder * gdp_v_dim);
    }
    // the plan's section 3: h x d x v FP32 state + the conv history, per GDP layer
    int64_t gdp_state_bytes() const {
        return (int64_t)n_gdp() *
               (gdp_qk_heads * gdp_qk_dim * gdp_v_dim * 4 + (conv_kernel - 1) * gdp_channels() * 4);
    }
};

// ---- metadata accessors
inline bool meta_int(const std::map<std::string, maya::MetaValue>& m, const std::string& key, int64_t& out) {
    auto it = m.find(key);
    if (it == m.end()) return false;
    const maya::MetaValue& v = it->second;
    switch (v.type) {
    case maya::MetaType::U8:
    case maya::MetaType::I8:
    case maya::MetaType::U16:
    case maya::MetaType::I16:
    case maya::MetaType::U32:
    case maya::MetaType::I32:
    case maya::MetaType::U64:
    case maya::MetaType::I64:
        out = (int64_t)v.u;
        return true;
    default:
        return false;
    }
}
inline bool meta_array(const std::map<std::string, maya::MetaValue>& m, const std::string& key,
                       std::vector<int64_t>& out) {
    auto it = m.find(key);
    if (it == m.end()) return false;
    const maya::MetaValue& v = it->second;
    if (v.type != maya::MetaType::ARRAY || (int64_t)v.items.size() != (int64_t)v.count) return false;
    out.clear();
    out.reserve(v.items.size());
    for (const auto& e : v.items) out.push_back((int64_t)e.u);
    return true;
}
inline double meta_num(const std::map<std::string, maya::MetaValue>& m, const std::string& key) {
    auto it = m.find(key);
    return (it == m.end() || !it->second.is_num()) ? 0.0 : it->second.num();
}

// geometry_from_meta: the block list is rebuilt from the per-block arrays (no pattern string is stored;
// mirror of ref.py's geometry_from_gguf). Throws with the key that is missing or wrong.
inline Geometry geometry_from_meta(const std::map<std::string, maya::MetaValue>& m, const std::string& arch) {
    const std::string p = arch + ".";
    auto need = [&](const char* key) -> int64_t {
        int64_t v = 0;
        if (!meta_int(m, p + key, v)) throw std::runtime_error("missing or non-integer " + p + key);
        return v;
    };
    Geometry g;
    {
        auto a = m.find("general.architecture");
        if (a == m.end()) throw std::runtime_error("missing general.architecture");
        if (a->second.s != "nemochonk")
            throw std::runtime_error("architecture is '" + a->second.s + "', this loader requires 'nemochonk'");
    }
    auto it = m.find("general.name");
    if (it != m.end() && it->second.type == maya::MetaType::STRING) g.name = it->second.s;
    const int64_t n = need("block_count");
    g.dim = need("embedding_length");
    g.vocab_size = need("vocab_size");
    g.context = need("context_length");
    g.n_heads = need("attention.head_count");
    g.head_dim = need("attention.key_length");
    g.n_experts = need("expert_count");
    g.topk = need("expert_used_count");
    g.latent = need("moe_latent_size");
    g.idx_heads = need("attention.indexer.head_count");
    g.idx_dim = need("attention.indexer.key_length");
    g.idx_topk = need("attention.indexer.top_k");
    g.conv_kernel = need("ssm.conv_kernel");
    g.gdp_qk_heads = need("ssm.group_count");
    g.gdp_qk_dim = need("ssm.state_size");
    g.gdp_v_heads = need("ssm.time_step_rank");
    const int64_t inner = need("ssm.inner_size");
    g.n_stream = (int)need("hyper_connection.count");
    {
        auto k = m.find(p + "router_bias_space");
        if (k == m.end() || k->second.type != maya::MetaType::STRING)
            throw std::runtime_error("missing " + p + "router_bias_space");
        g.router_bias_space = k->second.s;
    }
    {
        auto k = m.find(p + "expert_weights_scale");
        if (k == m.end() || !k->second.is_num()) throw std::runtime_error("missing " + p + "expert_weights_scale");
        g.routed_scale = k->second.num();
    }
    {
        auto k = m.find(p + "expert_weights_norm");
        if (k == m.end() || k->second.type != maya::MetaType::BOOL)
            throw std::runtime_error("missing " + p + "expert_weights_norm");
        g.renorm_normalized = k->second.u != 0;
    }
    {
        int64_t v = 1;
        if (meta_int(m, p + "expert_shared_count", v)) g.n_shared = v;
    }
    int64_t n_mtp = 0;
    meta_int(m, p + "nextn_predict_layers", n_mtp);
    if (auto k = m.find(p + "ssm.decay_min"); k != m.end() && k->second.is_num()) {
        g.decay_min = k->second.num();
        g.has_decay_min = true;
    }
    g.norm_eps = meta_num(m, p + "attention.layer_norm_rms_epsilon");
    g.idx_norm_eps = meta_num(m, p + "attention.layer_norm_epsilon");
    if (g.gdp_v_heads <= 0 || inner % g.gdp_v_heads)
        throw std::runtime_error(p + "ssm.inner_size is not a multiple of ssm.time_step_rank");
    g.gdp_v_dim = inner / g.gdp_v_heads;

    std::vector<int64_t> kv, ff, fe;
    if (!meta_array(m, p + "attention.head_count_kv", kv))
        throw std::runtime_error("missing or truncated " + p + "attention.head_count_kv");
    if (!meta_array(m, p + "feed_forward_length", ff))
        throw std::runtime_error("missing or truncated " + p + "feed_forward_length");
    if (!meta_array(m, p + "expert_feed_forward_length", fe))
        throw std::runtime_error("missing or truncated " + p + "expert_feed_forward_length");
    if ((int64_t)kv.size() != n || (int64_t)ff.size() != n || (int64_t)fe.size() != n)
        throw std::runtime_error("the per-block arrays do not have block_count entries");
    const int64_t trunk = n - n_mtp;
    if (n_mtp < 0 || trunk <= 0)
        throw std::runtime_error("block_count / nextn_predict_layers do not leave a trunk");
    for (int64_t i = 0; i < n; ++i) {
        if (ff[i] && fe[i]) throw std::runtime_error("block " + std::to_string(i) + " is both dense and MoE");
        if (ff[i] > g.hidden_dim) g.hidden_dim = ff[i];
        if (kv[i] > g.n_kv_heads) g.n_kv_heads = kv[i];
        if (fe[i] > g.expert_hidden) g.expert_hidden = fe[i];
    }
    if (g.n_kv_heads <= 0) throw std::runtime_error("no block carries an attention head_count_kv");
    int sub = 0;
    for (int64_t i = 0; i < n; ++i) {
        Block b;
        b.index = (int)i;
        b.mixer = kv[i] == 0 ? 'g' : 'd';
        b.ffn = ff[i] != 0 ? 'd' : (fe[i] != 0 ? 'm' : 'n');
        b.mtp = i >= trunk;
        if (b.mtp && (b.mixer != 'd' || b.ffn != 'm'))
            throw std::runtime_error("the MTP block must be DSA + MoE");
        if (!b.mtp) {
            const int cnt = 1 + (b.ffn != 'n' ? 1 : 0);
            for (int j = 0; j < cnt; ++j) b.sublayers.push_back(sub++);
        }
        g.blocks.push_back(std::move(b));
    }
    g.has_mtp = n_mtp > 0;
    g.kv_arr = kv;
    g.ff_arr = ff;
    g.fe_arr = fe;
    return g;
}

// validate: the geometry the N0 kernels are written for (the from_params rule + the int8 K/V rule).
inline void validate_geometry(const Geometry& g) {
    if (g.num_householder != 3 || g.relu2_clamp_scale != 16)
        throw std::runtime_error("unsupported NemoChonk update count or activation (num_householder " +
                                 std::to_string(g.num_householder) + ", squared_relu_tanh_clamp_scale " +
                                 std::to_string(g.relu2_clamp_scale) + "; the kernels are for 3 and 16)");
    if (g.dim <= 0 || g.vocab_size <= 0 || g.n_heads <= 0 || g.topk <= 0 || g.n_experts < g.topk)
        throw std::runtime_error("the geometry is not usable (dim " + std::to_string(g.dim) + ", vocab " +
                                 std::to_string(g.vocab_size) + ", experts " + std::to_string(g.n_experts) + "/" +
                                 std::to_string(g.topk) + ")");
    if (g.head_dim % 32 || g.idx_dim % 32)
        throw std::runtime_error("head_dim / indexer key_length are not multiples of 32 (the int8 K/V rule)");
    if (g.latent <= 0 || g.expert_hidden <= 0)
        throw std::runtime_error("the MoE latent / hidden sizes are not positive");
    if (g.conv_kernel < 1 || g.gdp_qk_dim <= 0 || g.gdp_v_dim <= 0)
        throw std::runtime_error("the GDP shape is not usable");
}

// read_params_json: the two constants the GGUF does not carry (the review's N2 for N0.2). A flat scanner
// for the two known keys; params.json is the release's own file.
inline void read_params_json(const std::string& path, Geometry& g) {
    std::ifstream fh(path);
    if (!fh) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << fh.rdbuf();
    const std::string s = ss.str();
    auto scan = [&](const char* key, bool integer) -> double {
        const std::string k = std::string("\"") + key + "\"";
        size_t pos = s.find(k);
        if (pos == std::string::npos) throw std::runtime_error(std::string("params.json lacks ") + key);
        pos = s.find(':', pos + k.size());
        if (pos == std::string::npos) throw std::runtime_error(std::string("malformed ") + key + " in " + path);
        char* end = nullptr;
        const double v = std::strtod(s.c_str() + pos + 1, &end);
        if (end == s.c_str() + pos + 1) throw std::runtime_error(std::string("malformed ") + key + " in " + path);
        if (integer && v != std::llround(v)) throw std::runtime_error(std::string(key) + " must be an integer");
        return v;
    };
    g.relu2_clamp_scale = scan("squared_relu_tanh_clamp_scale", false);
    g.num_householder = (int)std::llround(scan("num_householder", true));
}

// ---- the two name maps (mirror of tools/nemochonk/names.py; the facts are llama.cpp's converter at
// 3ea58b12 and the release's own safetensors names)
struct Spec {
    std::string kind;
    int block = -1;
    std::vector<int64_t> shape;   // GGUF order (ne0 first)
    bool f32 = false;
    bool expert = false;
    std::string blk() const { return block < 0 ? kind : "blk." + std::to_string(block) + "." + kind; }
};

struct OrigEntry {
    const char* kind;
    const char* orig;
    char sub;
};
inline const std::vector<OrigEntry>& orig_table() {
    static const std::vector<OrigEntry> t = {
        {"attn_norm.weight", "attention_norm.weight", 'm'},
        {"hc_attn_read.weight", "attention_connection.reader.read_logit", 'm'},
        {"hc_attn_write.weight", "attention_connection.writer.write_logit", 'm'},
        {"hc_attn_mix.weight", "attention_connection.writer.discount.retention_logit", 'm'},
        {"attn_q.weight", "attention.wq.weight", 'm'},
        {"attn_k.weight", "attention.wk.weight", 'm'},
        {"attn_v.weight", "attention.wv.weight", 'm'},
        {"attn_output.weight", "attention.wo.weight", 'm'},
        {"attn_gate.weight", "attention.wo_gate.weight", 'm'},
        {"ssm_conv1d.weight", "attention.conv1d.weight", 'm'},
        {"ssm_alpha.weight", "attention.w_decay.weight", 'm'},
        {"ssm_beta.weight", "attention.w_beta.weight", 'm'},
        {"ssm_a.weight", "attention.decay.A_log", 'm'},
        {"ssm_dt.bias", "attention.decay.dt_bias", 'm'},
        {"ssm_norm.weight", "attention.o_norm.weight", 'm'},
        {"indexer.q_norm.weight", "attention.indexer.q_input_norm.weight", 'm'},
        {"indexer.q_norm.bias", "attention.indexer.q_input_norm.bias", 'm'},
        {"indexer.k_norm.weight", "attention.indexer.k_norm.weight", 'm'},
        {"indexer.k_norm.bias", "attention.indexer.k_norm.bias", 'm'},
        {"indexer.attn_q_b.weight", "attention.indexer.wq_b.weight", 'm'},
        {"indexer.attn_k.weight", "attention.indexer.wk.weight", 'm'},
        {"indexer.proj.weight", "attention.indexer.weights_proj.weight", 'm'},
        {"ffn_norm.weight", "ffn_norm.weight", 'f'},
        {"hc_ffn_read.weight", "ffn_connection.reader.read_logit", 'f'},
        {"hc_ffn_write.weight", "ffn_connection.writer.write_logit", 'f'},
        {"hc_ffn_mix.weight", "ffn_connection.writer.discount.retention_logit", 'f'},
        {"ffn_up.weight", "ffn.ffn.w1.weight", 'f'},
        {"ffn_down.weight", "ffn.ffn.w2.weight", 'f'},
        {"hc_moe_read.weight", "shortcut_moe_reader.read_logit", 'f'},
        {"ffn_pre_exp_norm.weight", "shortcut_moe_pre_norm.weight", 'f'},
        {"ffn_gate_inp.weight", "gate.weight", 'f'},
        {"exp_probs_b.bias", "router_biases", 'f'},
        {"ffn_latent_down.weight", "routed_expert_down_proj.weight", 'f'},
        {"ffn_latent_up.weight", "routed_expert_up_proj.weight", 'f'},
        {"ffn_routed_norm.weight", "routed_expert_norm.weight", 'f'},
        {"ffn_up_exps.weight", "experts.w1.weight", 'f'},
        {"ffn_down_exps.weight", "experts.w2.weight", 'f'},
        {"ffn_up_shexp.weight", "shared_experts.w1.weight", 'f'},
        {"ffn_down_shexp.weight", "shared_experts.w2.weight", 'f'},
    };
    return t;
}
inline const std::map<std::string, std::string>& orig_mtp() {
    static const std::map<std::string, std::string> t = {
        {"nextn.eh_proj.weight", "mtp_linear.weight"},
        {"nextn.enorm.weight", "mtp_norm_e.weight"},
        {"nextn.hnorm.weight", "mtp_norm_h.weight"},
        {"nextn.shared_head_norm.weight", "mtp_norm.weight"},
    };
    return t;
}
inline const std::map<std::string, std::string>& orig_global() {
    static const std::map<std::string, std::string> t = {
        {"token_embd.weight", "tok_embeddings.weight"},
        {"output_norm.weight", "norm.weight"},
        {"output.weight", "output.weight"},
        {"hc_head_read.weight", "wide_residual_readout.read_logit"},
    };
    return t;
}
inline const std::set<std::string>& blk_globals() {
    static const std::set<std::string> t = {"token_embd.weight", "output.weight", "output_norm.weight",
                                            "hc_head_read.weight"};
    return t;
}
inline const std::set<std::string>& f32_kinds() {
    static const std::set<std::string> t = {"ffn_gate_inp.weight", "ssm_conv1d.weight", "indexer.proj.weight",
                                            "hc_attn_mix.weight", "hc_ffn_mix.weight"};
    return t;
}

inline std::vector<Spec> specs(const Geometry& p) {
    const int64_t E = p.dim, V = p.vocab_size, S = p.n_stream;
    const int64_t hd = p.head_dim, nh = p.n_heads, nkv = p.n_kv_heads;
    const int64_t h = p.gdp_qk_heads, d = p.gdp_qk_dim, v = p.gdp_qk_heads * p.gdp_v_dim, r = p.num_householder,
                  k = p.conv_kernel;
    const int64_t ih = p.idx_heads, idim = p.idx_dim;
    const int64_t lat = p.latent, fexp = p.expert_hidden, ne = p.n_experts;
    std::vector<Spec> out;
    auto add = [&](const char* kind, int block, std::vector<int64_t> shape, bool expert = false) {
        Spec s;
        s.kind = kind;
        s.block = block;
        s.shape = std::move(shape);
        s.expert = expert;
        s.f32 = s.shape.size() == 1 || ends_with(s.kind, "_norm.weight") || f32_kinds().count(s.kind) != 0 ||
                !ends_with(s.kind, ".weight");
        out.push_back(std::move(s));
    };
    add("token_embd.weight", -1, {E, V});
    add("output.weight", -1, {E, V});
    if (p.n_trunk() > 0) {
        add("output_norm.weight", -1, {E});
        add("hc_head_read.weight", -1, {S});
    }
    for (const Block& b : p.blocks) {
        const int i = b.index;
        add("attn_norm.weight", i, {E});
        if (b.mtp) {
            add("nextn.eh_proj.weight", i, {2 * E, E});
            add("nextn.enorm.weight", i, {E});
            add("nextn.hnorm.weight", i, {E});
            add("nextn.shared_head_norm.weight", i, {E});
        } else {
            add("hc_attn_read.weight", i, {S});
            add("hc_attn_write.weight", i, {S});
            add("hc_attn_mix.weight", i, {S, S});
        }
        if (b.mixer == 'g') {
            add("attn_q.weight", i, {E, h * d});
            add("attn_k.weight", i, {E, h * d * r});
            add("attn_v.weight", i, {E, v * r});
            add("attn_output.weight", i, {v, E});
            add("attn_gate.weight", i, {E, v});
            add("ssm_conv1d.weight", i, {k, h * d + r * (h * d + v)});
            add("ssm_alpha.weight", i, {E, h});
            add("ssm_beta.weight", i, {E, h * r});
            add("ssm_a.weight", i, {h});
            add("ssm_dt.bias", i, {h});
            add("ssm_norm.weight", i, {v});
        } else {
            add("attn_q.weight", i, {E, hd * nh});
            add("attn_k.weight", i, {E, hd * nkv});
            add("attn_v.weight", i, {E, hd * nkv});
            add("attn_output.weight", i, {hd * nh, E});
            add("indexer.q_norm.weight", i, {E});
            add("indexer.q_norm.bias", i, {E});
            add("indexer.k_norm.weight", i, {idim});
            add("indexer.k_norm.bias", i, {idim});
            add("indexer.attn_q_b.weight", i, {E, idim * ih});
            add("indexer.attn_k.weight", i, {E, idim});
            add("indexer.proj.weight", i, {E, ih});
        }
        if (b.ffn == 'n') continue;
        add("ffn_norm.weight", i, {E});
        if (!b.mtp) {
            add("hc_ffn_read.weight", i, {S});
            add("hc_ffn_write.weight", i, {S});
            add("hc_ffn_mix.weight", i, {S, S});
        }
        if (b.ffn == 'd') {
            add("ffn_up.weight", i, {E, p.hidden_dim});
            add("ffn_down.weight", i, {p.hidden_dim, E});
        } else {
            if (!b.mtp) add("hc_moe_read.weight", i, {S});
            add("ffn_pre_exp_norm.weight", i, {E});
            add("ffn_gate_inp.weight", i, {E, ne});
            add("exp_probs_b.bias", i, {ne});
            add("ffn_latent_down.weight", i, {E, lat});
            add("ffn_latent_up.weight", i, {lat, E});
            add("ffn_routed_norm.weight", i, {lat});
            add("ffn_up_exps.weight", i, {lat, fexp, ne}, true);
            add("ffn_down_exps.weight", i, {fexp, lat, ne}, true);
            add("ffn_up_shexp.weight", i, {E, fexp});
            add("ffn_down_shexp.weight", i, {fexp, E});
        }
    }
    return out;
}

inline std::string orig_name(const Geometry& g, const Spec& s) {
    if (s.block < 0) return orig_global().at(s.kind);
    const Block& b = g.blocks[s.block];
    if (b.mtp) {
        auto it = orig_mtp().find(s.kind);
        if (it != orig_mtp().end()) return it->second;
        for (const auto& e : orig_table())
            if (s.kind == e.kind) return std::string("mtp_layers.0.") + e.orig;
        throw std::runtime_error("no release name for " + s.kind);
    }
    for (const auto& e : orig_table()) {
        if (s.kind != e.kind) continue;
        const int sub = (e.sub == 'm' || b.sublayers.size() == 1) ? b.sublayers[0] : b.sublayers[1];
        return "layers." + std::to_string(sub) + "." + e.orig;
    }
    throw std::runtime_error("no release name for " + s.kind);
}

inline std::string blk_from_orig(const Geometry& g, const std::string& name) {
    for (const auto& [k, v] : orig_global())
        if (name == v) return k;
    const std::string last = "blk." + std::to_string(g.blocks.size() - 1) + ".";
    for (const auto& [k, v] : orig_mtp())
        if (name == v) return last + k;
    auto kind_of = [](const std::string& suffix) -> std::string {
        for (const auto& e : orig_table())
            if (suffix == e.orig) return e.kind;
        return {};
    };
    if (name.rfind("mtp_layers.0.", 0) == 0) {
        const std::string k = kind_of(name.substr(13));
        if (k.empty()) throw std::runtime_error("unknown release tensor name " + name);
        return last + k;
    }
    if (!name.starts_with("layers.")) throw std::runtime_error("unknown release tensor name " + name);
    const size_t dot = name.find('.', 7);
    if (dot == std::string::npos) throw std::runtime_error("unknown release tensor name " + name);
    int sub = 0;
    try {
        sub = std::stoi(name.substr(7, dot - 7));
    } catch (const std::exception&) {
        throw std::runtime_error("unknown release tensor name " + name);
    }
    const std::string k = kind_of(name.substr(dot + 1));
    if (k.empty()) throw std::runtime_error("unknown release tensor name " + name);
    for (const Block& b : g.blocks)
        for (int s : b.sublayers)
            if (s == sub) return "blk." + std::to_string(b.index) + "." + k;
    throw std::runtime_error("release sublayer " + std::to_string(sub) + " (" + name + ") is in no block");
}

// ---- F2: the per-block expert types and the tensors the file does not match
// One MoE block's expert quantization pair: the up tensor's type and the down tensor's type, read
// separately from the file's tensor directory (the Mac review's S9). The published files mix them per
// block: ggml-org's Q2_K file pairs up-MXFP4 with down-Q2_K in every block; the Xylolabs ladder files
// quantise their first 2-4 MoE blocks one tier up (the step-ups); Q3_K_XL bumps its first 4 MoE blocks
// to MXFP4. The sidecar expert index sizes each block's up and down stride with its own type.
struct ExpertPair {
    int block = 0;
    std::string up, down;
};

// A tensor the name maps know but whose shape the file does not match the spec with (NR12: magnitudedev's
// small BF16 output.weight, 46.1 M elements, whose role is open - QUESTIONS QF4). D-041: offered with a
// warning, never refused; it takes no part in the sizing and is reported for setup's warning.
struct UnresolvedTensor {
    std::string name;               // the file's tensor name, as written
    std::string blk_name;           // the blk name it maps to
    std::string kind;               // the spec kind ("output.weight")
    std::vector<int64_t> shape;     // the file's shape (GGUF order, trailing 1s stripped)
    std::string type;               // the file's type name
};

// One MoE block's sized entry of the per-block type map: the up and down types with their per-expert
// byte sizes (each from its own type's block geometry - the sidecar's per-type offsets' twins).
struct ExpertBlockInfo {
    int block = 0;
    std::string up, down;
    int64_t up_bytes = 0, down_bytes = 0, bytes = 0;
};

// ---- the ModelSpec (ARCH 3's struct, the plan's section 7) + describe()
struct ModelSpec {
    std::string family = "nemochonk", architecture = "nemochonk", name;
    std::string file, names_map = "blk";
    bool metadata_only = false;
    int64_t vocab = 0, context = 0;
    int blocks_total = 0, trunk_blocks = 0;
    bool mtp = false;
    int gdp_layers = 0, dsa_layers = 0, moe_layers = 0, dense_layers = 0;
    int64_t params_trunk = 0, params_routed = 0, params_mtp = 0;
    std::string expert_quant, dense_quant, layout;
    int expert_groups = 0, experts_per_group = 0, expert_topk = 0;
    int64_t expert_latent = 0, expert_hidden = 0, expert_params = 0, expert_bytes = 0, expert_bytes_total = 0;
    // F2: the per-block type map (empty = a uniform file), the block roles, the file's per-block hparam
    // lists, the MTP topology, the licence keys, the tensors the file does not match, and the tensor
    // tally ("the loader test identifies every tensor before its files ship", NR12)
    std::vector<ExpertBlockInfo> expert_block_infos;
    bool expert_mixed = false;
    std::vector<std::string> block_roles;
    std::vector<int64_t> kv_per_block, ff_per_block, fe_per_block;
    std::string mtp_topology;
    bool license_checked = false;
    std::vector<std::pair<std::string, std::string>> license;
    std::vector<UnresolvedTensor> unresolved;
    int tensors_mapped = 0, tensors_unresolved = 0;
    int kv_layers = 0;
    int64_t kv_per_layer = 0, kv_per_cell = 0;
    int index_layers = 0;
    int64_t index_per_layer = 0, index_per_cell = 0;
    int gdp_state_layers = 0;
    int64_t gdp_fixed = 0, mtp_window_fixed = 0;
    int64_t decode_experts = 0, decode_dense_head = 0, decode_total = 0;
    int64_t dense_trunk = 0, dense_mtp = 0, head_bytes = 0, embedding_bytes = 0;
    int64_t answer_reserve = 32768;
    std::string det = "E1";
};

inline std::string layout_label(const std::string& expert, const std::string& dense) {
    if (expert == "MXFP4" && dense == "BF16") return "MXFP4+BF16";
    if (expert == "MXFP4" && dense == "Q8_0") return "MXFP4+Q8_0";
    if (expert == "IQ3_S" && dense == "Q8_0") return "IQ3_S+Q8_0";
    if ((expert == "IQ2_XXS" || expert == "IQ2_XS" || expert == "IQ2_S" || expert == "IQ2_M") && dense == "Q8_0")
        return "IQ2-class+Q8_0";
    return "other";
}

// describe(): the plan's section 7 numbers from the geometry. types (blk name -> type name) gives a real
// file's per-tensor quantizations; a null types is the uniform estimate the plan's section 3/6 tables use
// (every non-expert tensor at the dense quant, bytes accumulated in double and rounded at the end).
// F2's two optional inputs: skip is the set of blk names the file does not match (the unresolved
// tensors - excluded from the sizing entirely, their role is open); expert_blocks is the file's per-block
// expert type map (each block's up and down sized with its own type; a MoE block absent from it - the
// sidecar topology's MTP block - keeps its params and drops out of the byte totals, the separate MTP
// file carries its own sizes).
inline ModelSpec describe(const Geometry& g, const Quant& expert, const Quant& dense,
                          const std::map<std::string, std::string>* types,
                          const std::set<std::string>* skip = nullptr,
                          const std::vector<ExpertPair>* expert_blocks = nullptr) {
    validate_geometry(g);
    ModelSpec s;
    s.name = g.name;
    s.vocab = g.vocab_size;
    s.context = g.context;
    s.blocks_total = (int)g.blocks.size();
    s.trunk_blocks = g.n_trunk();
    s.mtp = g.has_mtp;
    s.gdp_layers = g.n_gdp();
    s.dsa_layers = g.n_dsa();
    s.moe_layers = g.n_moe();
    s.dense_layers = g.n_dense();
    for (const Block& b : g.blocks) {
        std::string r = b.mixer == 'g' ? "gdp" : "dsa";
        if (b.mtp) r = "mtp";
        else if (b.ffn == 'd') r += "+dense";
        else if (b.ffn == 'm') r += "+moe";
        s.block_roles.push_back(std::move(r));
    }
    s.kv_per_block = g.kv_arr;
    s.ff_per_block = g.ff_arr;
    s.fe_per_block = g.fe_arr;
    const std::vector<Spec> sp = specs(g);
    int64_t p_trunk = 0, p_routed = 0, p_mtp = 0;
    for (const auto& x : sp) {
        if (skip && skip->count(x.blk())) continue;   // unresolved: the spec's shape is not the file's
        const int64_t n = prod(x.shape);
        if (x.block >= 0 && g.blocks[x.block].mtp) p_mtp += n;
        else {
            p_trunk += n;
            if (x.expert) p_routed += n;
        }
    }
    s.params_trunk = p_trunk;
    s.params_routed = p_routed;
    s.params_mtp = p_mtp;
    const int64_t per_matrix = g.latent * g.expert_hidden;
    s.expert_bytes = (int64_t)expert.bytes((uint64_t)per_matrix * 2);
    if (!s.expert_bytes)
        throw std::runtime_error("expert quant " + expert.name + " has no block geometry for the expert shape");
    s.expert_quant = expert.name;
    s.dense_quant = dense.name;
    s.layout = layout_label(expert.name, dense.name);
    s.expert_groups = g.n_moe() + (g.has_mtp && g.blocks.back().ffn == 'm' ? 1 : 0);
    s.experts_per_group = (int)g.n_experts;
    s.expert_topk = (int)g.topk;
    s.expert_latent = g.latent;
    s.expert_hidden = g.expert_hidden;
    s.expert_params = per_matrix * 2;
    s.expert_bytes_total = (int64_t)s.expert_groups * g.n_experts * s.expert_bytes;
    // F2: the per-block type map. Every MoE block's up and down are sized with their own type's block
    // geometry; expert_mixed says the file is not one quant for all blocks (the Q2_K pair has up !=
    // down in every block even when the pair is uniform - the Mac review's S9).
    int64_t decode_block_experts = 0;
    bool have_block_experts = false;
    if (expert_blocks) {
        for (const Block& b : g.blocks) {
            if (b.ffn != 'm') continue;
            const ExpertPair* ep = nullptr;
            for (const auto& e : *expert_blocks)
                if (e.block == b.index) ep = &e;
            if (!ep) continue;   // the sidecar topology's MTP block: this file carries none of it
            const Quant qu = quant_for(ep->up), qd = quant_for(ep->down);
            ExpertBlockInfo bi;
            bi.block = b.index;
            bi.up = ep->up;
            bi.down = ep->down;
            bi.up_bytes = (int64_t)qu.bytes((uint64_t)per_matrix);
            bi.down_bytes = (int64_t)qd.bytes((uint64_t)per_matrix);
            if (!bi.up_bytes || !bi.down_bytes)
                throw std::runtime_error("block " + std::to_string(b.index) + ": expert quant " +
                                         (bi.up_bytes ? ep->down : ep->up) +
                                         " has no block geometry for the expert shape");
            bi.bytes = bi.up_bytes + bi.down_bytes;
            s.expert_block_infos.push_back(bi);
            if (!b.mtp) {
                decode_block_experts += (int64_t)g.topk * bi.bytes;
                have_block_experts = true;
            }
        }
        if (!s.expert_block_infos.empty()) {
            int64_t total = 0;
            for (const auto& bi : s.expert_block_infos) total += (int64_t)g.n_experts * bi.bytes;
            s.expert_bytes_total = total;
            // bytes_per_expert becomes the first block's real up+down cost (the uniform file's value is
            // that same number; a mixed file's per-block map is the source of truth)
            s.expert_bytes = s.expert_block_infos[0].bytes;
            // the layout label: one uniform pair reads "up/down+dense"; a file whose blocks differ
            // reads "mixed" (the JSON's experts.blocks map is the source of truth)
            const ExpertBlockInfo& first = s.expert_block_infos[0];
            bool same = true, up_eq_down = first.up == first.down;
            for (const auto& bi : s.expert_block_infos)
                if (bi.up != first.up || bi.down != first.down) same = false;
            if (same && up_eq_down && first.up == expert.name) {
                // uniform: the label stays the file-level one
            } else if (same) {
                s.expert_quant = first.up + "/" + first.down;
                s.layout = s.expert_quant + "+" + dense.name;
            } else {
                s.expert_quant = "mixed";
                s.layout = "mixed+" + dense.name;
            }
            s.expert_mixed = !same || !up_eq_down || first.up != expert.name;
        }
    }
    double acc_trunk = 0, acc_mtp = 0, acc_head = 0, acc_emb = 0;
    for (const auto& x : sp) {
        if (x.expert) continue;
        if (skip && skip->count(x.blk())) continue;   // unresolved: no part in the sizing
        const int64_t n = prod(x.shape);
        double b;
        if (types) {
            const auto it = types->find(x.blk());
            if (it == types->end()) {
                // absent from the file (the sidecar topology's MTP block): the params count (above),
                // the bytes ride the separate MTP file's own sizes
                continue;
            }
            const Quant q = quant_for(it->second);
            const uint64_t wb = q.bytes((uint64_t)n);
            if (!wb)
                throw std::runtime_error("tensor " + x.blk() + ": quant " + q.name + " does not divide its shape");
            b = (double)wb;
        } else {
            b = (double)n * dense.bytes_per_element();
        }
        if (x.block >= 0 && g.blocks[x.block].mtp) acc_mtp += b;
        else if (x.kind == "output.weight") acc_head += b;
        else if (x.kind == "token_embd.weight") acc_emb += b;
        else acc_trunk += b;
    }
    s.dense_trunk = (int64_t)std::llround(acc_trunk);
    s.dense_mtp = (int64_t)std::llround(acc_mtp);
    s.head_bytes = (int64_t)std::llround(acc_head);
    s.embedding_bytes = (int64_t)std::llround(acc_emb);
    s.kv_layers = g.n_dsa() + (g.has_mtp ? 1 : 0);
    s.kv_per_layer = 2 * g.n_kv_heads * g.head_dim + 2 * g.n_kv_heads * (g.head_dim / 32);
    s.kv_per_cell = (int64_t)s.kv_layers * s.kv_per_layer;
    s.index_layers = s.kv_layers;
    s.index_per_layer = g.idx_dim + g.idx_dim / 32;
    s.index_per_cell = (int64_t)s.index_layers * s.index_per_layer;
    s.gdp_state_layers = g.n_gdp();
    s.gdp_fixed = g.gdp_state_bytes();
    s.mtp_window_fixed = 4 * s.gdp_fixed;   // the plan's estimate: ~4 GDP states while drafting (section 3)
    // the per-block map sizes the decode read per block (a mixed file's blocks are not one size)
    s.decode_experts = have_block_experts ? decode_block_experts
                                          : (int64_t)g.n_moe() * g.topk * s.expert_bytes;
    s.decode_dense_head = s.dense_trunk + s.head_bytes;
    s.decode_total = s.decode_experts + s.decode_dense_head;
    return s;
}

inline std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') {
            o += '\\';
            o += c;
        } else if ((unsigned char)c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned char)c);
            o += buf;
        } else {
            o += c;
        }
    }
    return o;
}

inline std::string gib(int64_t bytes) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.10g", (double)bytes / (double)(1ULL << 30));
    return buf;
}

inline std::string json_i64_array(const std::vector<int64_t>& v) {
    std::string o = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) o += ", ";
        o += std::to_string(v[i]);
    }
    return o + "]";
}

inline std::string to_json(const ModelSpec& s, const std::string& file, bool metadata_only,
                           const std::string& names_map) {
    int64_t gib_experts = (int64_t)s.moe_layers * s.experts_per_group * s.expert_bytes;
    int64_t gib_mtp_experts = s.mtp ? (int64_t)s.experts_per_group * s.expert_bytes : 0;
    if (!s.expert_block_infos.empty()) {   // a mixed file's expert bytes are the per-block map's sum
        gib_experts = 0;
        gib_mtp_experts = 0;
        for (const ExpertBlockInfo& bi : s.expert_block_infos) {
            const int64_t b = (int64_t)s.experts_per_group * bi.bytes;
            if (s.mtp && bi.block == s.blocks_total - 1) gib_mtp_experts += b;
            else gib_experts += b;
        }
    }
    const int64_t gib_total = gib_experts + gib_mtp_experts + s.dense_trunk + s.head_bytes + s.embedding_bytes +
                              s.dense_mtp;
    std::ostringstream o;
    o << "{\n";
    o << "  \"family\": \"" << json_escape(s.family) << "\",\n";
    o << "  \"architecture\": \"" << json_escape(s.architecture) << "\",\n";
    o << "  \"name\": \"" << json_escape(s.name) << "\",\n";
    o << "  \"file\": \"" << json_escape(file) << "\",\n";
    o << "  \"names_map\": \"" << json_escape(names_map) << "\",\n";
    o << "  \"metadata_only\": " << (metadata_only ? "true" : "false") << ",\n";
    o << "  \"vocab\": " << s.vocab << ",\n";
    o << "  \"context\": " << s.context << ",\n";
    o << "  \"blocks\": {\"total\": " << s.blocks_total << ", \"trunk\": " << s.trunk_blocks
      << ", \"mtp\": " << (s.mtp ? "true" : "false") << ", \"gdp\": " << s.gdp_layers << ", \"dsa\": "
      << s.dsa_layers << ", \"moe\": " << s.moe_layers << ", \"dense\": " << s.dense_layers;
    if (!s.block_roles.empty()) {
        o << ", \"roles\": [";
        for (size_t i = 0; i < s.block_roles.size(); ++i) {
            if (i) o << ", ";
            o << "\"" << json_escape(s.block_roles[i]) << "\"";
        }
        o << "]";
    }
    o << "},\n";
    o << "  \"params\": {\"trunk\": " << s.params_trunk << ", \"routed\": " << s.params_routed << ", \"mtp\": "
      << s.params_mtp << ", \"total\": " << (s.params_trunk + s.params_mtp) << "},\n";
    o << "  \"quant\": {\"experts\": \"" << json_escape(s.expert_quant) << "\", \"dense\": \""
      << json_escape(s.dense_quant) << "\", \"layout\": \"" << json_escape(s.layout) << "\"";
    if (s.expert_mixed) o << ", \"mixed\": true";
    o << "},\n";
    o << "  \"experts\": {\"groups\": " << s.expert_groups << ", \"per_group\": " << s.experts_per_group
      << ", \"topk\": " << s.expert_topk << ", \"latent\": " << s.expert_latent << ", \"hidden\": "
      << s.expert_hidden << ", \"params_per_expert\": " << s.expert_params << ", \"bytes_per_expert\": "
      << s.expert_bytes << ", \"bytes_total\": " << s.expert_bytes_total;
    if (!s.expert_block_infos.empty()) {
        // F2: the file's per-block expert type map (the sidecar's per-type offsets' twin)
        o << ", \"blocks\": [";
        for (size_t i = 0; i < s.expert_block_infos.size(); ++i) {
            const ExpertBlockInfo& bi = s.expert_block_infos[i];
            if (i) o << ", ";
            o << "{\"block\": " << bi.block << ", \"up\": \"" << json_escape(bi.up) << "\", \"down\": \""
              << json_escape(bi.down) << "\", \"up_bytes\": " << bi.up_bytes << ", \"down_bytes\": "
              << bi.down_bytes << ", \"bytes\": " << bi.bytes << "}";
        }
        o << "]";
    }
    o << "},\n";
    o << "  \"state\": {\n";
    o << "    \"kv\": {\"tiers\": [\"vram\", \"host\"], \"layers\": " << s.kv_layers << ", \"bytes_per_layer\": "
      << s.kv_per_layer << ", \"bytes_per_cell\": " << s.kv_per_cell << "},\n";
    o << "    \"index_keys\": {\"tiers\": [\"vram\"], \"layers\": " << s.index_layers << ", \"bytes_per_layer\": "
      << s.index_per_layer << ", \"bytes_per_cell\": " << s.index_per_cell << "},\n";
    o << "    \"gdp\": {\"tiers\": [\"vram\", \"host\"], \"layers\": " << s.gdp_state_layers
      << ", \"fixed_bytes\": " << s.gdp_fixed << "},\n";
    o << "    \"mtp_windows\": {\"tiers\": [\"vram\"], \"fixed_bytes\": " << s.mtp_window_fixed
      << ", \"estimate\": \"~4 GDP states while drafting (plan section 3)\"}\n";
    o << "  },\n";
    o << "  \"decode\": {\"experts\": " << s.decode_experts << ", \"dense_head\": " << s.decode_dense_head
      << ", \"total\": " << s.decode_total << "},\n";
    o << "  \"dense_bytes\": {\"trunk\": " << s.dense_trunk << ", \"mtp\": " << s.dense_mtp << ", \"head\": "
      << s.head_bytes << ", \"embedding\": " << s.embedding_bytes << "},\n";
    o << "  \"layout_gib\": {\"experts\": " << gib(gib_experts) << ", \"mtp_experts\": " << gib(gib_mtp_experts)
      << ", \"dense\": " << gib(s.dense_trunk) << ", \"head\": " << gib(s.head_bytes) << ", \"embedding\": "
      << gib(s.embedding_bytes) << ", \"mtp_dense\": " << gib(s.dense_mtp) << ", \"total\": " << gib(gib_total)
      << "},\n";
    // F2: the file's per-block hparam lists, the MTP topology, the licence keys and the tensor tally
    if (!s.kv_per_block.empty()) {
        o << "  \"hparams_per_block\": {\"head_count_kv\": " << json_i64_array(s.kv_per_block)
          << ", \"feed_forward_length\": " << json_i64_array(s.ff_per_block)
          << ", \"expert_feed_forward_length\": " << json_i64_array(s.fe_per_block) << "},\n";
    }
    if (!s.mtp_topology.empty())
        o << "  \"mtp_topology\": \"" << json_escape(s.mtp_topology) << "\",\n";
    if (s.tensors_mapped > 0)
        o << "  \"tensors\": {\"mapped\": " << s.tensors_mapped << ", \"unresolved\": " << s.tensors_unresolved
          << "},\n";
    if (s.license_checked) {
        o << "  \"license\": {\"present\": " << (s.license.empty() ? "false" : "true") << ", \"keys\": {";
        for (size_t i = 0; i < s.license.size(); ++i) {
            if (i) o << ", ";
            o << "\"" << json_escape(s.license[i].first) << "\": \"" << json_escape(s.license[i].second) << "\"";
        }
        o << "}},\n";
    }
    if (!s.unresolved.empty()) {
        o << "  \"unresolved\": [";
        for (size_t i = 0; i < s.unresolved.size(); ++i) {
            const UnresolvedTensor& u = s.unresolved[i];
            if (i) o << ", ";
            o << "{\"name\": \"" << json_escape(u.name) << "\", \"blk\": \"" << json_escape(u.blk_name)
              << "\", \"kind\": \"" << json_escape(u.kind) << "\", \"type\": \"" << json_escape(u.type)
              << "\", \"shape\": " << json_i64_array(u.shape) << "}";
        }
        o << "],\n";
    }
    o << "  \"caps\": {\"read_beside\": true, \"keep_read\": true, \"layer_pause\": true, \"images\": true, "
      << "\"kv_host_tier\": true, \"parallel\": [\"layer_split\", \"cpu_lane\"], \"drafts\": [\"mtp\"], "
      << "\"turbo\": []},\n";
    o << "  \"det\": \"" << json_escape(s.det) << "\",\n";
    o << "  \"answer_reserve\": " << s.answer_reserve << "\n";
    o << "}\n";
    return o.str();
}

// ---- load
struct Loaded {
    Geometry geo;
    std::string path;
    std::unique_ptr<maya::GgufFile> file;
    std::map<std::string, const maya::TensorInfo*> tensors;   // blk name -> tensor (into file->tensors())
    std::map<std::string, std::string> tensor_types;          // blk name -> type name (real files only)
    Quant expert, dense;
    std::string layout, names_map = "blk";
    bool metadata_only = false;
    // F2: the per-block expert types (each MoE block's up and down, read separately), the file-level
    // mixed flag, the MTP topology ("none" / "embedded" / "sidecar"; files with tensors only), the
    // licence keys as written (general.license*), and the tensors the file does not match
    std::vector<ExpertPair> expert_blocks;
    bool expert_mixed = false;
    std::string mtp_topology;
    std::map<std::string, std::string> license;
    std::vector<UnresolvedTensor> unresolved;
    std::set<std::string> unresolved_blk;
};

inline Loaded load(const std::string& path, const std::string& params_path, const std::string& expert_override,
                   const std::string& dense_override) {
    Loaded L;
    L.path = path;
    L.file = std::make_unique<maya::GgufFile>(path);
    const maya::GgufFile& f = *L.file;
    if (const auto* sc = f.get("split.count"); sc && sc->u > 1)
        throw std::runtime_error("a split GGUF of " + std::to_string(sc->u) + " shards: N0.2 reads a single shard");
    L.geo = geometry_from_meta(f.metadata(), "nemochonk");
    if (!params_path.empty()) read_params_json(params_path, L.geo);
    validate_geometry(L.geo);

    // F2: the licence keys, as the file wrote them (plan section 2: only ggml-org's headers carry
    // general.license*; the Xylolabs / magnitudedev headers carry none - setup's licence-by-provenance
    // needs the absence recorded, not guessed)
    for (const auto& [k, v] : f.metadata())
        if (k.starts_with("general.license"))
            L.license[k] = v.type == maya::MetaType::STRING
                               ? v.s
                               : std::string("<") + std::to_string((int)v.type) + ">";

    // the name map: every tensor is blk.* (or a blk-only global) or a release name (or an orig-only
    // global); "output.weight" is a valid name in both maps and sets neither flag; mixed is refused
    const auto& ts = f.tensors();
    bool any_orig = false, any_blk = false;
    for (const auto& t : ts) {
        const bool is_blk = t.name.starts_with("blk.") || t.name == "token_embd.weight" ||
                            t.name == "output_norm.weight" || t.name == "hc_head_read.weight";
        const bool is_orig = t.name.starts_with("layers.") || t.name.starts_with("mtp_") ||
                             t.name == "tok_embeddings.weight" || t.name == "norm.weight" ||
                             t.name == "wide_residual_readout.read_logit";
        if (is_blk) any_blk = true;
        else if (is_orig) any_orig = true;
        else if (t.name != "output.weight")
            throw std::runtime_error("unrecognised tensor name " + t.name + " in " + path);
    }
    if (any_orig && any_blk) throw std::runtime_error("mixed blk / release tensor names in " + path);
    L.names_map = any_orig ? "orig" : "blk";
    for (const auto& t : ts) {
        const std::string bn = L.names_map == "orig" ? blk_from_orig(L.geo, t.name) : t.name;
        if (!L.tensors.emplace(bn, &t).second) throw std::runtime_error("two tensors map to " + bn);
    }
    const std::vector<Spec> sp = specs(L.geo);
    // F2: the MTP topology. The file either carries the MTP block's tensors (embedded - magnitudedev's
    // mains, and this tree's fixtures), declares the MTP block but carries none of it (sidecar -
    // ggml-org's main pairs with its separate mtp file; the missing tensors ride that file), or
    // declares no MTP at all (none - Xylolabs). The sidecar case loads: the MTP block's specs are
    // not required, and every other tensor still is.
    const int mtp_block = L.geo.has_mtp ? (int)L.geo.blocks.size() - 1 : -1;
    const std::string mtp_prefix =
        mtp_block >= 0 ? "blk." + std::to_string(mtp_block) + "." : std::string();
    bool any_mtp_tensor = false;
    for (const auto& [bn, t] : L.tensors)
        if (!mtp_prefix.empty() && bn.starts_with(mtp_prefix)) any_mtp_tensor = true;
    if (!ts.empty()) {
        const std::set<std::string> known = [&]() {
            std::set<std::string> k;
            for (const auto& x : sp) k.insert(x.blk());
            return k;
        }();
        for (const auto& [bn, t] : L.tensors)
            if (!known.count(bn)) throw std::runtime_error("unexpected tensor " + bn + " in " + path);
        for (const auto& x : sp) {
            auto it = L.tensors.find(x.blk());
            if (it == L.tensors.end()) {
                if (mtp_block >= 0 && !any_mtp_tensor && x.block == mtp_block) continue;   // sidecar
                throw std::runtime_error("missing tensor " + x.blk() + " in " + path);
            }
            const maya::TensorInfo& t = *it->second;
            const std::vector<uint64_t> want(x.shape.begin(), x.shape.end());
            if (strip_ones(t.shape) != want) {
                // NR12 / D-041: the maps know the tensor but the file's shape does not match it
                // (magnitudedev's small BF16 output.weight - QUESTIONS QF4 keeps its role open).
                // Identify it, warn, never refuse: it takes no part in the sizing and is reported.
                UnresolvedTensor u;
                u.name = t.name;
                u.blk_name = x.blk();
                u.kind = x.kind;
                for (auto d : strip_ones(t.shape)) u.shape.push_back((int64_t)d);
                u.type = maya::ggml_type_name(t.type);
                L.unresolved.push_back(u);
                L.unresolved_blk.insert(x.blk());
                L.tensors.erase(it);
                std::string e = "tensor " + x.blk() + ": the file's " + t.name + " shape";
                for (auto d : t.shape) e += " " + std::to_string(d);
                e += " does not match the spec's; recorded unresolved, offered with a warning (D-041)";
                std::fprintf(stderr, "nemochonk: warning: %s\n", e.c_str());
                continue;
            }
            int be = 0, bb = 0;
            if (!block_geometry_ext(t.type, be, bb))
                throw std::runtime_error("tensor " + x.blk() + ": unrecognised ggml type id " +
                                         std::to_string(t.type));
            L.tensor_types[x.blk()] = maya::ggml_type_name(t.type);
        }
        L.metadata_only = false;
        L.mtp_topology = any_mtp_tensor ? "embedded" : (mtp_block >= 0 ? "sidecar" : "none");
        // F2: the per-block expert types - each MoE block's up and down read separately from the
        // tensor directory (the Q2_K file's pair, the step-ups, Q3_K_XL's bumped blocks; S9)
        for (const Block& b : L.geo.blocks) {
            if (b.ffn != 'm') continue;
            const std::string up_name = "blk." + std::to_string(b.index) + ".ffn_up_exps.weight";
            const std::string down_name = "blk." + std::to_string(b.index) + ".ffn_down_exps.weight";
            auto up = L.tensor_types.find(up_name);
            auto down = L.tensor_types.find(down_name);
            if (up == L.tensor_types.end() || down == L.tensor_types.end()) {
                if (b.mtp) continue;   // sidecar: the MTP block's experts ride the separate MTP file
                throw std::runtime_error("no expert tensors for block " + std::to_string(b.index));
            }
            L.expert_blocks.push_back(ExpertPair{b.index, up->second, down->second});
        }
        for (const auto& ep : L.expert_blocks)
            if (ep.up != ep.down) L.expert_mixed = true;
        for (size_t i = 1; i < L.expert_blocks.size(); ++i)
            if (L.expert_blocks[i].up != L.expert_blocks[0].up ||
                L.expert_blocks[i].down != L.expert_blocks[0].down)
                L.expert_mixed = true;
    } else {
        L.metadata_only = true;
    }
    // the quantizations: detected from the file's tensor directory, or given (a metadata-only file has none)
    std::string expert_tn, dense_tn;
    if (!L.metadata_only) {
        for (const auto& x : sp)
            if (x.expert && expert_tn.empty()) {
                const auto it = L.tensor_types.find(x.blk());
                if (it != L.tensor_types.end()) expert_tn = it->second;
            }
        std::map<std::string, int64_t> vote;
        for (const auto& x : sp) {
            if (x.expert) continue;
            const auto it = L.tensor_types.find(x.blk());
            if (it == L.tensor_types.end()) continue;   // sidecar MTP / unresolved: no vote
            const Quant q = quant_for(it->second);
            vote[it->second] += (int64_t)q.bytes((uint64_t)prod(x.shape));
        }
        for (const auto& [tn, n] : vote)
            if (dense_tn.empty() || n > vote[dense_tn]) dense_tn = tn;
        if (expert_tn.empty()) throw std::runtime_error("no expert tensors in " + path);
    }
    if (!expert_override.empty()) {
        if (!L.metadata_only && expert_override != expert_tn)
            throw std::runtime_error("--expert " + expert_override + " does not match the file's " + expert_tn);
        expert_tn = expert_override;
    } else if (L.metadata_only)
        throw std::runtime_error("a metadata-only file needs --expert and --dense");
    if (!dense_override.empty()) {
        if (!L.metadata_only && dense_override != dense_tn)
            throw std::runtime_error("--dense " + dense_override + " does not match the file's " + dense_tn);
        dense_tn = dense_override;
    } else if (L.metadata_only)
        throw std::runtime_error("a metadata-only file needs --expert and --dense");
    L.expert = quant_for(expert_tn);
    L.dense = quant_for(dense_tn);
    if (!L.expert.known()) throw std::runtime_error("unknown expert quant " + expert_tn);
    if (!L.dense.known()) throw std::runtime_error("unknown dense quant " + dense_tn);
    L.layout = layout_label(L.expert.name, L.dense.name);
    return L;
}

// ---- the MTP-only GGUF (the release's two-file layout, mtp-<model>-*.gguf): the MTP block's tensors alone,
// under either name map. The file's own metadata is not read (the trunk geometry carries it): every tensor maps
// to a kind of the MTP block that follows the trunk, named blk.<trunk block count>.<kind>. The blk scheme's own
// block index is irrelevant (one index across the file, any); the release scheme is the MTP names (mtp_linear,
// mtp_norm_e / _h, mtp_norm, mtp_layers.0.*). ffn_pre_exp_norm.weight is optional, as the Model reads it.
// Throws with the tensor that is missing, unknown, doubled or misshapen.
struct MtpLoaded {
    std::unique_ptr<maya::GgufFile> file;
    std::map<std::string, const maya::TensorInfo*> tensors;   // blk.<K>.<kind> -> tensor (into file->tensors())
    std::map<std::string, std::string> tensor_types;          // blk name -> type name
};

// The trunk's geometry with the MTP block a second file (load_mtp) fills appended: DSA + MoE, the index the
// block takes after the trunk - the geometry the two-file Model and its describe() walk.
inline Geometry with_mtp_block(const Geometry& trunk) {
    Geometry g = trunk;
    Block mb;
    mb.index = (int) trunk.blocks.size();
    mb.mixer = 'd';
    mb.ffn = 'm';
    mb.mtp = true;
    g.blocks.push_back(mb);
    g.has_mtp = true;
    return g;
}

inline MtpLoaded load_mtp(const std::string& path, const Geometry& trunk) {
    MtpLoaded M;
    M.file = std::make_unique<maya::GgufFile>(path);
    const maya::GgufFile& f = *M.file;
    if (const auto* sc = f.get("split.count"); sc && sc->u > 1)
        throw std::runtime_error("a split GGUF of " + std::to_string(sc->u) + " shards: N0.2 reads a single shard");
    // the expected tensors: the trunk's geometry with the block the second file fills appended
    const Geometry mg = with_mtp_block(trunk);
    const std::string pre = "blk." + std::to_string(mg.blocks.back().index) + ".";
    std::map<std::string, std::vector<int64_t>> want;   // kind -> shape (GGUF order); the MTP block's alone
    for (const Spec& s : specs(mg))
        if (s.block >= 0 && mg.blocks[(size_t) s.block].mtp) want[s.kind] = s.shape;
    auto kind_of = [](const std::string& name) -> std::string {
        for (const auto& e : orig_table())
            if (name == e.orig) return e.kind;
        return {};
    };
    std::map<std::string, const maya::TensorInfo*> by_kind;
    bool any_blk = false, any_orig = false;
    int blk_index = -1;
    for (const auto& t : f.tensors()) {
        std::string kind;
        if (t.name.starts_with("blk.")) {
            any_blk = true;
            const size_t d1 = t.name.find('.', 4);
            bool digits = d1 != std::string::npos && d1 > 4;
            for (size_t i = 4; digits && i < d1; ++i) digits = t.name[i] >= '0' && t.name[i] <= '9';
            if (!digits) throw std::runtime_error("unrecognised tensor name " + t.name + " in " + path);
            const int idx = std::stoi(t.name.substr(4, d1 - 4));
            if (blk_index >= 0 && idx != blk_index)
                throw std::runtime_error("the MTP file's blk tensors carry two block indices in " + path);
            blk_index = idx;
            kind = t.name.substr(d1 + 1);
        } else if (t.name.starts_with("mtp_")) {
            any_orig = true;
            for (const auto& kv : orig_mtp())
                if (t.name == kv.second) {
                    kind = kv.first;
                    break;
                }
            if (kind.empty() && t.name.rfind("mtp_layers.0.", 0) == 0) kind = kind_of(t.name.substr(13));
            if (kind.empty()) throw std::runtime_error("unknown release tensor name " + t.name + " in " + path);
        } else if (t.name == "output.weight" || t.name == "token_embd.weight" || t.name == "output_norm.weight") {
            // a self-contained nextn GGUF (the release's mtp-<model>.gguf, llama.cpp's layout) repeats the trunk's
            // shared tensors: the Model reads them from the main pack, so the copy only has to be the trunk's shape
            const std::vector<uint64_t> want_shape = t.name == "output_norm.weight"
                ? std::vector<uint64_t>{(uint64_t) trunk.dim}
                : std::vector<uint64_t>{(uint64_t) trunk.dim, (uint64_t) trunk.vocab_size};
            if (strip_ones(t.shape) != want_shape)
                throw std::runtime_error("the MTP file's " + t.name + " is not the trunk's shape in " + path);
            continue;
        } else {
            throw std::runtime_error("not an MTP tensor: " + t.name + " in " + path);
        }
        if (!by_kind.emplace(kind, &t).second)
            throw std::runtime_error("two tensors map to " + kind + " in " + path);
    }
    if (any_orig && any_blk) throw std::runtime_error("mixed blk / release tensor names in " + path);
    if (f.tensors().empty()) throw std::runtime_error("no tensors in " + path);
    for (const auto& kv : want) {
        if (kv.first == "ffn_pre_exp_norm.weight") continue;   // optional, as the Model reads it
        auto it = by_kind.find(kv.first);
        if (it == by_kind.end()) throw std::runtime_error("missing tensor " + pre + kv.first + " in " + path);
        const maya::TensorInfo& t = *it->second;
        if (strip_ones(t.shape) != std::vector<uint64_t>(kv.second.begin(), kv.second.end())) {
            std::string e = "tensor " + pre + kv.first + ": shape";
            for (auto d : t.shape) e += " " + std::to_string(d);
            e += " vs";
            for (auto d : kv.second) e += " " + std::to_string(d);
            throw std::runtime_error(e + " in " + path);
        }
    }
    for (const auto& kv : by_kind) {
        if (!want.count(kv.first)) throw std::runtime_error("unexpected tensor " + pre + kv.first + " in " + path);
        int be = 0, bb = 0;
        if (!block_geometry_ext(kv.second->type, be, bb))
            throw std::runtime_error("tensor " + pre + kv.first + ": unrecognised ggml type id " +
                                     std::to_string(kv.second->type) + " in " + path);
        M.tensors[pre + kv.first] = kv.second;
        M.tensor_types[pre + kv.first] = maya::ggml_type_name(kv.second->type);
    }
    return M;
}

// ---- the sidecar expert index (ARCH 11: expert -> offset, built once by setup in seconds). Plain text:
// one record per (block, expert); the up and down slices are contiguous per expert in the GGUF. F2: each
// block's up and down stride is sized with its own type (the Mac review's S9 - t_up and t_down read
// separately; the Q2_K file's up-MXFP4 / down-Q2_K pair, the step-ups and Q3_K_XL's bumped blocks give
// a block up_bytes != down_bytes, and a file's blocks differ from each other).
struct ExpertRecord {
    int block = 0;
    std::string up_tensor, down_tensor;
    uint64_t up_offset = 0, up_bytes = 0, down_offset = 0, down_bytes = 0;
};
struct ExpertIndex {
    std::string model;
    uint64_t data_start = 0;
    std::vector<ExpertRecord> records;
};

inline ExpertIndex build_expert_index(const Loaded& L) {
    if (L.metadata_only) throw std::runtime_error("a metadata-only file has no tensors to index");
    ExpertIndex ix;
    ix.model = L.path;
    const size_t slash = ix.model.find_last_of("/\\");
    if (slash != std::string::npos) ix.model = ix.model.substr(slash + 1);
    ix.data_start = L.file->data_start();
    const int64_t per = L.geo.latent * L.geo.expert_hidden;
    for (const Block& b : L.geo.blocks) {
        if (b.ffn != 'm') continue;
        const std::string up_name = "blk." + std::to_string(b.index) + ".ffn_up_exps.weight";
        const std::string down_name = "blk." + std::to_string(b.index) + ".ffn_down_exps.weight";
        auto up = L.tensors.find(up_name);
        auto down = L.tensors.find(down_name);
        if (up == L.tensors.end() || down == L.tensors.end()) {
            // the sidecar topology's MTP block: this file carries none of its tensors - the separate
            // MTP file indexes its own. Any other block missing them is corruption (load() refuses it).
            if (b.mtp) continue;
            throw std::runtime_error("no expert tensors for block " + std::to_string(b.index));
        }
        // F2 (S9): the block's up and down strides are sized with the block's own types, read
        // separately - the file's tensor directory is the authority (a metadata map that disagrees
        // cannot move an offset), so the type id each tensor carries is what sizes its stride. This is
        // the same pair the loader read into L.expert_blocks (built from L.tensor_types, which is the
        // tensor's own type name); a block absent from that map (the sidecar topology's MTP block,
        // already skipped above) keeps the file-level expert quant.
        const std::string up_t = maya::ggml_type_name(up->second->type);
        const std::string down_t = maya::ggml_type_name(down->second->type);
        const int64_t up_stride = (int64_t) quant_for(up_t).bytes((uint64_t) per);
        const int64_t down_stride = (int64_t) quant_for(down_t).bytes((uint64_t) per);
        if (!up_stride || !down_stride)
            throw std::runtime_error("the expert quants " + up_t + " / " + down_t +
                                     " have no geometry for the expert shape");
        const uint64_t up_total = (uint64_t) up_stride * L.geo.n_experts;
        const uint64_t down_total = (uint64_t) down_stride * L.geo.n_experts;
        if (up->second->offset + up_total > L.file->file_size() - L.file->data_start())
            throw std::runtime_error(up_name + ": the expert tensors do not fit the file");
        if (down->second->offset + down_total > L.file->file_size() - L.file->data_start())
            throw std::runtime_error(down_name + ": the expert tensors do not fit the file");
        for (uint64_t e = 0; e < (uint64_t) L.geo.n_experts; ++e) {
            ExpertRecord r;
            r.block = b.index;
            r.up_tensor = up_name;
            r.up_offset = L.file->data_start() + up->second->offset + e * (uint64_t) up_stride;
            r.up_bytes = (uint64_t) up_stride;
            r.down_tensor = down_name;
            r.down_offset = L.file->data_start() + down->second->offset + e * (uint64_t) down_stride;
            r.down_bytes = (uint64_t) down_stride;
            ix.records.push_back(std::move(r));
        }
    }
    return ix;
}

inline std::string expert_index_to_text(const ExpertIndex& ix) {
    std::ostringstream o;
    o << "# nemochonk expert index v1\n";
    o << "model " << ix.model << "\n";
    o << "data_start " << ix.data_start << "\n";
    for (const auto& r : ix.records)
        o << r.block << " " << r.up_tensor << " " << r.up_offset << " " << r.up_bytes << " " << r.down_tensor
          << " " << r.down_offset << " " << r.down_bytes << "\n";
    return o.str();
}

inline ExpertIndex expert_index_from_text(const std::string& text) {
    ExpertIndex ix;
    std::istringstream in(text);
    std::string line;
    bool have_model = false;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (line.starts_with("model ")) {
            ix.model = line.substr(6);
            have_model = true;
        } else if (line.starts_with("data_start ")) {
            ix.data_start = std::strtoull(line.c_str() + 11, nullptr, 10);
        } else {
            ExpertRecord r;
            std::istringstream l(line);
            if (!(l >> r.block >> r.up_tensor >> r.up_offset >> r.up_bytes >> r.down_tensor >> r.down_offset >>
                  r.down_bytes))
                throw std::runtime_error("malformed expert index line: " + line);
            ix.records.push_back(std::move(r));
        }
    }
    if (!have_model) throw std::runtime_error("the expert index has no model line");
    return ix;
}

// verify(): recompute the index from the file and compare every record; also bound every slice.
inline void expert_index_verify(const ExpertIndex& ix, const Loaded& L) {
    const ExpertIndex want = build_expert_index(L);
    if (ix.records.size() != want.records.size())
        throw std::runtime_error("the index has " + std::to_string(ix.records.size()) + " records, the file has " +
                                 std::to_string(want.records.size()));
    for (size_t i = 0; i < want.records.size(); ++i) {
        const ExpertRecord& a = ix.records[i];
        const ExpertRecord& b = want.records[i];
        if (a.block != b.block || a.up_tensor != b.up_tensor || a.up_offset != b.up_offset ||
            a.up_bytes != b.up_bytes || a.down_tensor != b.down_tensor || a.down_offset != b.down_offset ||
            a.down_bytes != b.down_bytes)
            throw std::runtime_error("record " + std::to_string(i) + " (block " + std::to_string(b.block) +
                                     ") does not match the file");
        if (a.up_offset + a.up_bytes > L.file->file_size() || a.down_offset + a.down_bytes > L.file->file_size())
            throw std::runtime_error("record " + std::to_string(i) + " lies past the end of the file");
    }
}

} // namespace nemochonk::loader