// models/glimmer/loader/gguf_loader.hpp - GL0.2: the Muse Glimmer family's GGUF loader, describe() and the
// 3-file pack (model + dflash drafter + mmproj). Header-only, CPU-only, no runtime dependency (the GL0 rule):
// the GGUF read is maya_artifact's header-only reader, the hparam key set mirrors llama.cpp 3cf03257's
// muse-glimmer / dflash loaders (as tools/glimmer/geometry.py records it from the real headers), the tensor
// maps mirror tools/glimmer/tiny.py's layout, and the ModelSpec is PLAN-glimmer section 7's. Published
// quantizations are supported as offered (no requantizing): a ggml type the tree has no block geometry for -
// one we cannot run - is named, tensor and type, one error line each, and never aborts the process (D-054).
// Errors are std::runtime_error with the key / tensor / type that failed.
#pragma once

#include "saguaro/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmer::loader {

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
inline std::string to_lower(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}
inline std::string dir_of(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}
inline std::string base_name(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

// ---- quantization types: the tree's ggml block table (maya::block_geometry). No estimate types for this
// family; a type with no geometry is one we cannot run (named per tensor at load, D-054).
struct Quant {
    std::string name;
    int be = 0, bb = 0;
    bool known() const { return be > 0 && bb > 0; }
    uint64_t bytes(uint64_t elements) const {
        if (be <= 0 || elements % (uint64_t)be) return 0;
        return elements / (uint64_t)be * (uint64_t)bb;
    }
    double bytes_per_element() const { return be > 0 ? (double)bb / (double)be : 0.0; }
};

inline Quant quant_for(const std::string& name) {
    for (uint32_t t = 0; t < 256; ++t) {
        const char* n = maya::ggml_type_name(t);
        if (n && n[0] != '?' && name == n) {
            Quant q;
            q.name = name;
            int be = 0, bb = 0;
            if (maya::block_geometry(t, be, bb)) {
                q.be = be;
                q.bb = bb;
            }
            return q;
        }
    }
    throw std::runtime_error("unknown quant type '" + name + "'");
}

// one line naming the tensor and the type (D-054): empty when the type maps - which needs both a name in
// the tree's table and a block geometry (IQ1_M has the geometry but no name: one we cannot run)
inline std::string unsupported_type_line(uint32_t t, const std::string& tensor) {
    const char* n = maya::ggml_type_name(t);
    int be = 0, bb = 0;
    if (n && n[0] != '?' && maya::block_geometry(t, be, bb)) return {};
    std::string o = "tensor " + tensor + ": type ";
    o += (n && n[0] != '?') ? n : "?";
    o += " (ggml id " + std::to_string(t) + ") is not a type we run";
    return o;
}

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
inline std::string meta_str(const std::map<std::string, maya::MetaValue>& m, const std::string& key) {
    auto it = m.find(key);
    return (it == m.end() || it->second.type != maya::MetaType::STRING) ? std::string() : it->second.s;
}

// ---- the trunk's hparams (llama.cpp's load_arch_hparams for muse-glimmer, as tools/glimmer/geometry.py
// records the real header's keys). is_swa[i]: layer i is local (RoPE + SWA ring); !is_swa: global (NoPE).
struct Geometry {
    std::string name;
    int64_t vocab = 0, context = 0, embd = 0, n_layer = 0, ffn = 0;
    int64_t n_head = 0, n_kv = 0, head_dim = 0, rope_dim = 0;
    double norm_eps = 0, post_eps = 1e-8;   // post_eps: muse-glimmer.cpp's fixed post_norm_eps (not a GGUF key)
    double freq_base = 0, freq_base_swa = 0;
    int64_t window = 0;
    double softcap = 0, logit_scale = 1;
    std::vector<char> is_swa;   // one per layer

    int64_t n_local() const {
        int64_t n = 0;
        for (char c : is_swa) n += c != 0;
        return n;
    }
    int64_t n_global() const { return n_layer - n_local(); }
    std::vector<int64_t> global_layers() const {
        std::vector<int64_t> v;
        for (int64_t i = 0; i < n_layer; ++i)
            if (!is_swa[(size_t)i]) v.push_back(i);
        return v;
    }
};

// the drafter's hparams (llama.cpp's dflash loader, VARIANT_DFLASH2). target_layers indexes the TRUNK's
// layers (length = the drafter's block count is a coincidence of the pack, never a per-layer array).
struct DFlashGeometry {
    std::string name;
    int64_t vocab = 0, context = 0, embd = 0, n_layer = 0, ffn = 0;
    int64_t n_head = 0, n_kv = 0, head_dim = 0;
    double norm_eps = 0;
    double freq_base = 0;
    int64_t window = 0;
    bool causal = false;
    int64_t block_size = 0, conv_kernel = 0, conv_group = 0, selector_rank = 0, selector_top_k = 0;
    std::vector<int64_t> target_layers;
    std::vector<char> is_swa;

    int64_t conv_groups() const { return embd / conv_group; }
    int64_t conv_projected() const { return 2 * conv_kernel * conv_groups(); }
};

inline Geometry geometry_from_meta(const std::map<std::string, maya::MetaValue>& m) {
    const std::string p = "muse-glimmer.";
    auto need = [&](const char* key) -> int64_t {
        int64_t v = 0;
        if (!meta_int(m, p + key, v)) throw std::runtime_error("missing or non-integer " + p + key);
        return v;
    };
    if (meta_str(m, "general.architecture") != "muse-glimmer")
        throw std::runtime_error("architecture is '" + meta_str(m, "general.architecture") +
                                 "', this loader requires 'muse-glimmer'");
    Geometry g;
    g.name = meta_str(m, "general.name");
    g.vocab = need("vocab_size");
    g.context = need("context_length");
    g.embd = need("embedding_length");
    g.n_layer = need("block_count");
    g.ffn = need("feed_forward_length");
    g.n_head = need("attention.head_count");
    g.n_kv = need("attention.head_count_kv");
    g.head_dim = need("attention.key_length");
    {
        int64_t vl = 0;
        if (meta_int(m, p + "attention.value_length", vl) && vl != g.head_dim)
            throw std::runtime_error("attention.value_length " + std::to_string(vl) + " != attention.key_length " +
                                     std::to_string(g.head_dim));
    }
    g.norm_eps = meta_num(m, p + "attention.layer_norm_rms_epsilon");
    g.freq_base = meta_num(m, p + "rope.freq_base");
    g.freq_base_swa = meta_num(m, p + "rope.freq_base_swa");
    if (g.freq_base_swa <= 0) g.freq_base_swa = g.freq_base;
    {
        int64_t rd = 0;
        if (meta_int(m, p + "rope.dimension_count", rd)) g.rope_dim = rd;
    }
    if (g.rope_dim <= 0) g.rope_dim = g.head_dim;
    g.window = need("attention.sliding_window");
    g.softcap = meta_num(m, p + "final_logit_softcapping");
    {
        double ls = meta_num(m, p + "logit_scale");
        if (ls > 0) g.logit_scale = ls;
    }
    std::vector<int64_t> pat;
    if (!meta_array(m, p + "attention.sliding_window_pattern", pat))
        throw std::runtime_error("missing or truncated " + p + "attention.sliding_window_pattern");
    if ((int64_t)pat.size() != g.n_layer)
        throw std::runtime_error("sliding_window_pattern has " + std::to_string(pat.size()) +
                                 " entries, block_count is " + std::to_string(g.n_layer));
    for (int64_t v : pat) g.is_swa.push_back(v != 0 ? 1 : 0);
    return g;
}

inline DFlashGeometry dflash_geometry_from_meta(const std::map<std::string, maya::MetaValue>& m) {
    const std::string p = "dflash.";
    auto need = [&](const char* key) -> int64_t {
        int64_t v = 0;
        if (!meta_int(m, p + key, v)) throw std::runtime_error("missing or non-integer " + p + key);
        return v;
    };
    if (meta_str(m, "general.architecture") != "dflash")
        throw std::runtime_error("architecture is '" + meta_str(m, "general.architecture") +
                                 "', the drafter loader requires 'dflash'");
    DFlashGeometry g;
    g.name = meta_str(m, "general.name");
    // the published drafter's header carries no dflash.vocab_size (ref/real-headers-1219.txt); when the key
    // is absent load_drafter derives the vocab from the selector tensors. Present means strict, as before.
    if (m.count(p + "vocab_size")) g.vocab = need("vocab_size");
    g.context = need("context_length");
    g.embd = need("embedding_length");
    g.n_layer = need("block_count");
    g.ffn = need("feed_forward_length");
    g.n_head = need("attention.head_count");
    g.n_kv = need("attention.head_count_kv");
    g.head_dim = need("attention.key_length");
    g.norm_eps = meta_num(m, p + "attention.layer_norm_rms_epsilon");
    g.freq_base = meta_num(m, p + "rope.freq_base");
    g.window = need("attention.sliding_window");
    {
        auto it = m.find(p + "attention.causal");
        if (it != m.end() && it->second.type == maya::MetaType::BOOL) g.causal = it->second.u != 0;
    }
    g.block_size = need("block_size");
    g.conv_kernel = need("conv_kernel_size");
    g.conv_group = need("conv_group_size");
    g.selector_rank = need("selector_rank");
    g.selector_top_k = need("selector_top_k");
    if (!meta_array(m, p + "target_layers", g.target_layers))
        throw std::runtime_error("missing or truncated " + p + "target_layers");
    std::vector<int64_t> pat;
    if (!meta_array(m, p + "attention.sliding_window_pattern", pat))
        throw std::runtime_error("missing or truncated " + p + "attention.sliding_window_pattern");
    if ((int64_t)pat.size() != g.n_layer)
        throw std::runtime_error("sliding_window_pattern has " + std::to_string(pat.size()) +
                                 " entries, block_count is " + std::to_string(g.n_layer));
    for (int64_t v : pat) g.is_swa.push_back(v != 0 ? 1 : 0);
    return g;
}

// the geometry the GL0 kernels and the K/V formats are written for
inline void validate_geometry(const Geometry& g) {
    if (g.embd <= 0 || g.vocab <= 0 || g.context <= 0 || g.n_layer <= 0 || g.ffn <= 0)
        throw std::runtime_error("the geometry is not usable (embd " + std::to_string(g.embd) + ", vocab " +
                                 std::to_string(g.vocab) + ", layers " + std::to_string(g.n_layer) + ")");
    if (g.n_head <= 0 || g.n_kv <= 0 || g.n_head % g.n_kv)
        throw std::runtime_error("head_count " + std::to_string(g.n_head) + " / head_count_kv " +
                                 std::to_string(g.n_kv) + " do not divide");
    if (g.head_dim <= 0 || g.head_dim % 32)
        throw std::runtime_error("head_dim " + std::to_string(g.head_dim) +
                                 " is not a positive multiple of 32 (the INT4 g32 K/V rule)");
    if (g.rope_dim != g.head_dim)
        throw std::runtime_error("rope.dimension_count " + std::to_string(g.rope_dim) +
                                 " != head_dim (the model rotates the full head dim)");
    if (g.window <= 0) throw std::runtime_error("attention.sliding_window must be positive");
    if (g.n_local() < 1)
        throw std::runtime_error("the sliding_window_pattern needs at least one local (RoPE + SWA) layer");
    if (g.norm_eps <= 0 || g.freq_base <= 0 || g.logit_scale <= 0 || g.softcap < 0)
        throw std::runtime_error("the hparams are not usable (eps " + std::to_string(g.norm_eps) + ", theta " +
                                 std::to_string(g.freq_base) + ", logit_scale " + std::to_string(g.logit_scale) +
                                 ", softcap " + std::to_string(g.softcap) + ")");
}

inline void validate_dflash_geometry(const DFlashGeometry& g) {
    if (g.embd <= 0 || g.n_layer <= 0 || g.ffn <= 0)
        throw std::runtime_error("the drafter geometry is not usable");
    if (g.n_head <= 0 || g.n_kv <= 0 || g.n_head % g.n_kv) throw std::runtime_error("drafter heads do not divide");
    if (g.head_dim <= 0 || g.head_dim % 32) throw std::runtime_error("drafter head_dim is not a multiple of 32");
    if (g.window <= 0 || g.block_size <= 0 || g.conv_kernel < 1)
        throw std::runtime_error("the drafter's window / block_size / conv_kernel are not usable");
    if (g.conv_group <= 0 || g.embd % g.conv_group)
        throw std::runtime_error("conv_group_size " + std::to_string(g.conv_group) + " does not divide embd");
    if (g.selector_rank <= 0) throw std::runtime_error("selector_rank must be positive");
    if (g.selector_top_k < 1 || g.selector_top_k * (g.selector_top_k + 1) > g.embd)
        throw std::runtime_error("selector_top_k " + std::to_string(g.selector_top_k) +
                                 " violates llama.cpp's top_k*(top_k+1) <= embd rule");
    if (g.target_layers.empty()) throw std::runtime_error("the drafter has no target_layers");
    for (int64_t t : g.target_layers)
        if (t < 0) throw std::runtime_error("target_layers holds a negative layer");
}

// taps index the trunk's layers: checked against the model's block_count at pack level
inline void validate_taps(const DFlashGeometry& d, int64_t trunk_layers) {
    for (int64_t t : d.target_layers)
        if (t >= trunk_layers)
            throw std::runtime_error("dflash.target_layers holds " + std::to_string(t) +
                                     ", past the trunk's " + std::to_string(trunk_layers) + " layers");
}

// ---- the tensor maps (GGUF shape order: dim 0 varies fastest; the mirror of tools/glimmer/tiny.py)
struct Spec {
    std::string kind;
    int block = -1;
    std::vector<int64_t> shape;
    std::string name() const { return block < 0 ? kind : "blk." + std::to_string(block) + "." + kind; }
};

inline std::vector<Spec> main_specs(const Geometry& g) {
    const int64_t E = g.embd, V = g.vocab, F = g.ffn;
    const int64_t qdim = g.n_head * g.head_dim, kdim = g.n_kv * g.head_dim;
    std::vector<Spec> out;
    auto add = [&](const char* kind, int block, std::vector<int64_t> shape) {
        out.push_back(Spec{kind, block, std::move(shape)});
    };
    add("token_embd.weight", -1, {E, V});
    add("output_norm.weight", -1, {E});
    add("output.weight", -1, {E, V});
    for (int64_t i = 0; i < g.n_layer; ++i) {
        const int64_t b = i;
        add("attn_norm.weight", b, {E});
        add("post_attention_norm.weight", b, {E});
        add("attn_q.weight", b, {E, qdim});
        add("attn_k.weight", b, {E, kdim});
        add("attn_v.weight", b, {E, kdim});
        add("attn_gate.weight", b, {E, qdim});
        add("attn_output.weight", b, {qdim, E});
        add("attn_q_norm.weight", b, {g.head_dim});
        add("attn_k_norm.weight", b, {g.head_dim});
        add("ffn_norm.weight", b, {E});
        add("post_ffw_norm.weight", b, {E});
        add("ffn_gate.weight", b, {E, F});
        add("ffn_up.weight", b, {E, F});
        add("ffn_down.weight", b, {F, E});
    }
    return out;
}

inline std::vector<Spec> dflash_specs(const DFlashGeometry& g) {
    const int64_t E = g.embd, V = g.vocab, F = g.ffn;
    const int64_t qdim = g.n_head * g.head_dim, kdim = g.n_kv * g.head_dim;
    const int64_t conv_in = 2 * g.conv_kernel * g.conv_groups();
    std::vector<Spec> out;
    auto add = [&](const char* kind, int block, std::vector<int64_t> shape) {
        out.push_back(Spec{kind, block, std::move(shape)});
    };
    add("fc.weight", -1, {(int64_t)g.target_layers.size() * E, E});
    add("enc.output_norm.weight", -1, {E});
    add("output_norm.weight", -1, {E});
    for (int64_t i = 0; i < g.n_layer; ++i) {
        const int64_t b = i;
        add("attn_norm.weight", b, {E});
        add("attn_q.weight", b, {E, qdim});
        add("attn_k.weight", b, {E, kdim});
        add("attn_v.weight", b, {E, kdim});
        add("attn_output.weight", b, {qdim, E});
        add("attn_q_norm.weight", b, {g.head_dim});
        add("attn_k_norm.weight", b, {g.head_dim});
        add("ffn_norm.weight", b, {E});
        add("ffn_gate.weight", b, {E, F});
        add("ffn_up.weight", b, {E, F});
        add("ffn_down.weight", b, {F, E});
        add("attn_conv_base", b, {E, 2, g.conv_kernel});
        add("attn_conv_proj.weight", b, {E, conv_in});
        add("ffn_conv_base", b, {E, 2, g.conv_kernel});
        add("ffn_conv_proj.weight", b, {E, conv_in});
    }
    add("selector_hidden.weight", -1, {E, g.selector_rank});
    add("selector_predecessor.weight", -1, {g.selector_rank, V});
    add("selector_successor.weight", -1, {g.selector_rank, V});
    return out;
}

// ---- load one GGUF: hparams, the tensor map, every tensor's type (the ones we cannot run are collected
// as one line each and thrown together - D-054: named, never an abort)
struct LoadedFile {
    std::string path;
    std::unique_ptr<maya::GgufFile> file;
    std::map<std::string, const maya::TensorInfo*> tensors;   // spec name -> tensor (into file->tensors())
    std::map<std::string, std::string> tensor_types;          // spec name -> type name
    std::map<std::string, int64_t> quant_bytes;               // type name -> bytes in this file
    std::string dominant;                                     // the type carrying the most bytes
};

inline LoadedFile open_file(const std::string& path) {
    LoadedFile L;
    L.path = path;
    L.file = std::make_unique<maya::GgufFile>(path);
    if (const auto* sc = L.file->get("split.count"); sc && sc->u > 1)
        throw std::runtime_error("a split GGUF of " + std::to_string(sc->u) + " shards: GL0.2 reads a single shard");
    return L;
}

inline void map_tensors(LoadedFile& L, const std::vector<Spec>& specs) {
    const maya::GgufFile& f = *L.file;
    const std::set<std::string> known = [&]() {
        std::set<std::string> k;
        for (const Spec& s : specs) k.insert(s.name());
        return k;
    }();
    for (const auto& t : f.tensors())
        if (!known.count(t.name)) throw std::runtime_error("unexpected tensor " + t.name + " in " + L.path);
    std::vector<std::string> type_errors;
    for (const Spec& s : specs) {
        const maya::TensorInfo* t = f.find(s.name());
        if (!t) throw std::runtime_error("missing tensor " + s.name() + " in " + L.path);
        if (strip_ones(t->shape) != std::vector<uint64_t>(s.shape.begin(), s.shape.end())) {
            std::string e = "tensor " + s.name() + ": shape";
            for (auto d : t->shape) e += " " + std::to_string(d);
            e += " vs";
            for (auto d : s.shape) e += " " + std::to_string(d);
            throw std::runtime_error(e);
        }
        const std::string line = unsupported_type_line(t->type, s.name());
        if (!line.empty()) {
            type_errors.push_back(line);
            continue;
        }
        L.tensors.emplace(s.name(), t);
        L.tensor_types[s.name()] = maya::ggml_type_name(t->type);
        const Quant q = quant_for(L.tensor_types[s.name()]);
        const uint64_t wb = q.bytes(t->elements());
        if (!wb) throw std::runtime_error("tensor " + s.name() + ": " + q.name + " does not divide its shape");
        L.quant_bytes[q.name] += (int64_t)wb;
    }
    if (!type_errors.empty()) {
        std::string e;
        for (const std::string& l : type_errors) {
            if (!e.empty()) e += "\n";
            e += l;
        }
        throw std::runtime_error(e);
    }
    for (const auto& [tn, n] : L.quant_bytes)
        if (L.dominant.empty() || n > L.quant_bytes.at(L.dominant)) L.dominant = tn;
}

struct ModelFile {
    LoadedFile L;
    Geometry geo;
};
struct DrafterFile {
    LoadedFile L;
    DFlashGeometry geo;
};

inline ModelFile load_model(const std::string& path) {
    ModelFile m;
    m.L = open_file(path);
    m.geo = geometry_from_meta(m.L.file->metadata());
    validate_geometry(m.geo);
    map_tensors(m.L, main_specs(m.geo));
    return m;
}

// the vocab the drafter's selector tensors are sized for, when the header carries no dflash.vocab_size:
// the selector_predecessor.weight shape's non-rank dimension (the published pack's header has no vocab
// key; map_tensors' shape check then verifies the derived value against every selector tensor)
inline int64_t derive_dflash_vocab(const maya::GgufFile& f, const DFlashGeometry& g) {
    const maya::TensorInfo* t = f.find("selector_predecessor.weight");
    if (!t || t->shape.size() < 2)
        throw std::runtime_error("the drafter has no dflash.vocab_size and no selector_predecessor.weight "
                                 "to derive the vocab from");
    const uint64_t a = t->shape[0], b = t->shape[1];
    if (a == (uint64_t)g.selector_rank) return (int64_t)b;
    if (b == (uint64_t)g.selector_rank) return (int64_t)a;
    throw std::runtime_error("selector_predecessor.weight is " + std::to_string(a) + "x" + std::to_string(b) +
                             ", which carries no selector_rank " + std::to_string(g.selector_rank));
}

inline DrafterFile load_drafter(const std::string& path) {
    DrafterFile d;
    d.L = open_file(path);
    d.geo = dflash_geometry_from_meta(d.L.file->metadata());
    if (d.geo.vocab <= 0) d.geo.vocab = derive_dflash_vocab(*d.L.file, d.geo);
    validate_dflash_geometry(d.geo);
    map_tensors(d.L, dflash_specs(d.geo));
    return d;
}

// ---- the mmproj: located by name beside the model and size-checked (magic + version + bytes); NOT loaded -
// GL1.5 streams the tower weights from it per encode (Q9)
struct MmprojInfo {
    std::string path;
    uint64_t bytes = 0;
    bool present = false;
};

inline std::string locate_pack_file(const std::string& dir, const char* needle) {
    std::vector<std::string> hits;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (!e.is_regular_file()) continue;
        const std::string n = to_lower(e.path().filename().string());
        if (n.find(needle) != std::string::npos && ends_with(n, ".gguf")) hits.push_back(e.path().string());
    }
    if (hits.empty()) return {};
    std::sort(hits.begin(), hits.end());
    return hits.front();
}

inline MmprojInfo size_check_gguf(const std::string& path) {
    std::ifstream fh(path, std::ios::binary);
    if (!fh) throw std::runtime_error("cannot open " + path);
    uint32_t magic = 0, version = 0;
    fh.read(reinterpret_cast<char*>(&magic), 4);
    fh.read(reinterpret_cast<char*>(&version), 4);
    if (!fh) throw std::runtime_error("cannot read the header of " + path);
    if (magic != 0x46554747u) throw std::runtime_error(path + ": not a GGUF file (bad magic)");
    if (version != 3) throw std::runtime_error(path + ": GGUF v" + std::to_string(version) + ", this reader handles v3");
    const uint64_t bytes = (uint64_t)std::filesystem::file_size(path);
    if (bytes < 24) throw std::runtime_error(path + ": too small to be a GGUF");
    MmprojInfo m;
    m.path = path;
    m.bytes = bytes;
    m.present = true;
    return m;
}

// the 3-file pack: the model given, the drafter and the mmproj located beside it by name unless given
struct Pack {
    LoadedFile model;
    Geometry geo;
    bool has_drafter = false;
    LoadedFile drafter;
    DFlashGeometry dgeo;
    MmprojInfo mmproj;
};

inline Pack load_pack(const std::string& model_path, const std::string& drafter_path,
                      const std::string& mmproj_path) {
    Pack p;
    ModelFile m = load_model(model_path);
    p.model = std::move(m.L);
    p.geo = m.geo;
    std::string dp = drafter_path, mp = mmproj_path;
    if (dp.empty()) dp = locate_pack_file(dir_of(model_path), "dflash");
    if (!dp.empty()) {
        DrafterFile d = load_drafter(dp);
        validate_taps(d.geo, p.geo.n_layer);
        p.drafter = std::move(d.L);
        p.dgeo = d.geo;
        p.has_drafter = true;
    }
    if (mp.empty()) mp = locate_pack_file(dir_of(model_path), "mmproj");
    if (!mp.empty()) p.mmproj = size_check_gguf(mp);
    return p;
}

// ---- the ModelSpec (PLAN-glimmer section 7) + describe()
struct ModelSpec {
    std::string family = "glimmer", architecture = "muse-glimmer", name;
    int64_t vocab = 0, context = 0;
    int64_t layers = 0, local_layers = 0, global_layers_n = 0;
    std::vector<int64_t> global_layer_ids;
    int64_t embd = 0, ffn = 0, n_head = 0, n_kv = 0, head_dim = 0;
    int64_t window = 0;
    double freq_base = 0, freq_base_swa = 0, norm_eps = 0, post_eps = 0, softcap = 0, logit_scale = 0;
    bool has_drafter = false;
    int64_t d_layers = 0, d_n_head = 0, d_n_kv = 0, d_head_dim = 0, d_block_size = 0, d_window = 0;
    int64_t d_conv_kernel = 0, d_conv_group = 0, d_rank = 0, d_topk = 0;
    std::vector<int64_t> d_taps;
    bool d_causal = false;
    // bytes
    int64_t per_layer = 0, head_bytes = 0, embedding_bytes = 0, output_norm_bytes = 0;
    int64_t on_card = 0, file_total = 0, drafter_total = 0;
    double on_card_gib = 0;
    // state (PLAN section 3's table)
    int64_t kv_global_int4 = 0, kv_global_int8 = 0, kv_global_fp16 = 0;
    int64_t kv_local_per_token = 0, kv_local_fixed = 0;
    int64_t drafter_kv_per_token = 0, drafter_kv_fixed = 0, drafter_taps_bytes = 0;
    int64_t answer_reserve = 32768;
    std::string det = "E1";
    std::string reasoning_default = "xhigh";
};

inline int64_t spec_bytes(const Spec& s, const Quant& uniform,
                          const std::map<std::string, std::string>* types) {
    const uint64_t n = (uint64_t)prod(s.shape);
    if (types) {
        auto it = types->find(s.name());
        if (it == types->end()) throw std::runtime_error("no type recorded for " + s.name());
        const Quant q = quant_for(it->second);
        const uint64_t wb = q.bytes(n);
        if (!wb) throw std::runtime_error("tensor " + s.name() + ": " + q.name + " does not divide its shape");
        return (int64_t)wb;
    }
    if (!uniform.known()) throw std::runtime_error("quant " + uniform.name + " has no block geometry");
    return (int64_t)std::llround((double)n * uniform.bytes_per_element());   // the estimate: no block rounding
}

inline ModelSpec describe(const Geometry& g, const Quant& uniform,
                          const std::map<std::string, std::string>* types, const DFlashGeometry* d,
                          const Quant& d_uniform, const std::map<std::string, std::string>* d_types) {
    validate_geometry(g);
    ModelSpec s;
    s.name = g.name;
    s.vocab = g.vocab;
    s.context = g.context;
    s.layers = g.n_layer;
    s.local_layers = g.n_local();
    s.global_layers_n = g.n_global();
    s.global_layer_ids = g.global_layers();
    s.embd = g.embd;
    s.ffn = g.ffn;
    s.n_head = g.n_head;
    s.n_kv = g.n_kv;
    s.head_dim = g.head_dim;
    s.window = g.window;
    s.freq_base = g.freq_base;
    s.freq_base_swa = g.freq_base_swa;
    s.norm_eps = g.norm_eps;
    s.post_eps = g.post_eps;
    s.softcap = g.softcap;
    s.logit_scale = g.logit_scale;

    const std::vector<Spec> sp = main_specs(g);
    int64_t layer_sum = 0;
    for (const Spec& x : sp) {
        const int64_t b = spec_bytes(x, uniform, types);
        if (x.block >= 0) layer_sum += b;
        else if (x.kind == "output.weight") s.head_bytes += b;
        else if (x.kind == "token_embd.weight") s.embedding_bytes += b;
        else if (x.kind == "output_norm.weight") s.output_norm_bytes += b;
        else throw std::runtime_error("unaccounted global tensor " + x.kind);
    }
    if (layer_sum % g.n_layer)
        throw std::runtime_error("the per-layer tensors do not divide into equal layers");
    s.per_layer = layer_sum / g.n_layer;
    s.on_card = s.layers * s.per_layer + s.head_bytes;
    s.file_total = s.on_card + s.embedding_bytes + s.output_norm_bytes;
    s.on_card_gib = (double)s.on_card / (double)(1ULL << 30);

    // K/V (PLAN section 3): the 13 global layers in the trained INT4 g32 (default, Q3) or the INT8 setting;
    // the 39 local layers a fixed FP16 ring of window + 16; the drafter's 5 x 8-head FP16 ring and its taps.
    const int64_t hd = g.head_dim, nkv = g.n_kv;
    const int64_t g4 = 2 * nkv * (hd / 2 + (hd / 32) * 4);    // K+V, 2 heads: 64 B codes + 16 B scale/offset
    const int64_t g8 = 2 * nkv * (hd + 2);                    // INT8 codes + one FP16 scale a head
    const int64_t g16 = 4 * nkv * hd;                         // FP16 (llama.cpp's default; the G2 base only)
    s.kv_global_int4 = s.global_layers_n * g4;
    s.kv_global_int8 = s.global_layers_n * g8;
    s.kv_global_fp16 = s.global_layers_n * g16;
    const int64_t l1 = 4 * nkv * hd;                          // one local layer, FP16 K+V, a token
    s.kv_local_per_token = s.local_layers * l1;
    s.kv_local_fixed = s.local_layers * (g.window + 16) * l1;

    if (d) {
        validate_dflash_geometry(*d);
        s.has_drafter = true;
        s.d_layers = d->n_layer;
        s.d_n_head = d->n_head;
        s.d_n_kv = d->n_kv;
        s.d_head_dim = d->head_dim;
        s.d_block_size = d->block_size;
        s.d_window = d->window;
        s.d_conv_kernel = d->conv_kernel;
        s.d_conv_group = d->conv_group;
        s.d_rank = d->selector_rank;
        s.d_topk = d->selector_top_k;
        s.d_taps = d->target_layers;
        s.d_causal = d->causal;
        for (const Spec& x : dflash_specs(*d)) s.drafter_total += spec_bytes(x, d_uniform, d_types);
        const int64_t dkv = d->n_layer * 4 * d->n_kv * d->head_dim;
        s.drafter_kv_per_token = dkv;
        s.drafter_kv_fixed = dkv * d->window;
        s.drafter_taps_bytes = (int64_t)d->target_layers.size() * d->embd * 2;   // FP16, DRAFT-3
    }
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

inline std::string quant_json(const std::map<std::string, int64_t>& quant_bytes, const std::string& dominant) {
    std::ostringstream o;
    o << "{\"dominant\": \"" << json_escape(dominant) << "\", \"types\": {";
    bool first = true;
    for (const auto& [tn, n] : quant_bytes) {
        if (!first) o << ", ";
        first = false;
        o << "\"" << json_escape(tn) << "\": " << n;
    }
    o << "}, \"mix\": \"";
    if (quant_bytes.size() == 1) {
        o << json_escape(dominant);
    } else {
        std::vector<std::pair<int64_t, std::string>> v;
        for (const auto& [tn, n] : quant_bytes) v.push_back({-n, tn});
        std::sort(v.begin(), v.end());
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) o << "+";
            o << json_escape(v[i].second);
        }
    }
    o << "\"}";
    return o.str();
}

inline std::string to_json(const ModelSpec& s, const Pack& p) {
    std::ostringstream o;
    o << "{\n";
    o << "  \"family\": \"" << json_escape(s.family) << "\",\n";
    o << "  \"architecture\": \"" << json_escape(s.architecture) << "\",\n";
    o << "  \"name\": \"" << json_escape(s.name) << "\",\n";
    o << "  \"files\": {\"model\": \"" << json_escape(p.model.path) << "\", \"drafter\": ";
    if (p.has_drafter) o << "\"" << json_escape(p.drafter.path) << "\"";
    else o << "null";
    o << ", \"mmproj\": ";
    if (p.mmproj.present) o << "\"" << json_escape(p.mmproj.path) << "\"";
    else o << "null";
    o << ", \"mmproj_bytes\": " << p.mmproj.bytes << "},\n";
    o << "  \"quant\": {\"model\": " << quant_json(p.model.quant_bytes, p.model.dominant)
      << ", \"drafter\": ";
    if (p.has_drafter) o << quant_json(p.drafter.quant_bytes, p.drafter.dominant);
    else o << "null";
    o << "},\n";
    o << "  \"model\": {\"vocab\": " << s.vocab << ", \"context\": " << s.context << ", \"layers\": " << s.layers
      << ", \"local\": " << s.local_layers << ", \"global\": " << s.global_layers_n << ", \"global_layers\": [";
    for (size_t i = 0; i < s.global_layer_ids.size(); ++i) {
        if (i) o << ", ";
        o << s.global_layer_ids[i];
    }
    o << "], \"embd\": " << s.embd << ", \"ffn\": " << s.ffn << ", \"heads\": " << s.n_head << ", \"kv_heads\": "
      << s.n_kv << ", \"head_dim\": " << s.head_dim << ", \"window\": " << s.window << ", \"rope_freq_base\": "
      << s.freq_base << ", \"rope_freq_base_swa\": " << s.freq_base_swa << ", \"norm_eps\": " << s.norm_eps
      << ", \"post_eps\": " << s.post_eps << ", \"softcap\": " << s.softcap << ", \"logit_scale\": " << s.logit_scale
      << "},\n";
    o << "  \"drafter\": ";
    if (s.has_drafter) {
        o << "{\"layers\": " << s.d_layers << ", \"heads\": " << s.d_n_head << ", \"kv_heads\": " << s.d_n_kv
          << ", \"head_dim\": " << s.d_head_dim << ", \"block_size\": " << s.d_block_size << ", \"window\": "
          << s.d_window << ", \"causal\": " << (s.d_causal ? "true" : "false") << ", \"conv_kernel\": "
          << s.d_conv_kernel << ", \"conv_group\": " << s.d_conv_group << ", \"selector_rank\": " << s.d_rank
          << ", \"selector_top_k\": " << s.d_topk << ", \"target_layers\": [";
        for (size_t i = 0; i < s.d_taps.size(); ++i) {
            if (i) o << ", ";
            o << s.d_taps[i];
        }
        o << "]}";
    } else {
        o << "null";
    }
    o << ",\n";
    o << "  \"bytes\": {\"per_layer\": " << s.per_layer << ", \"head\": " << s.head_bytes << ", \"embedding\": "
      << s.embedding_bytes << ", \"output_norm\": " << s.output_norm_bytes << ", \"on_card\": " << s.on_card
      << ", \"on_card_gib\": " << gib(s.on_card) << ", \"file_total\": " << s.file_total << ", \"drafter_total\": "
      << s.drafter_total << "},\n";
    o << "  \"must\": {\"layers\": " << s.layers << ", \"bytes_per_layer\": " << s.per_layer << ", \"head\": "
      << s.head_bytes << ", \"total\": " << s.on_card << ", \"embedding\": \"host RAM\"},\n";
    o << "  \"state\": {\n";
    o << "    \"kv_global\": {\"tiers\": [\"vram\", \"host\"], \"layers\": " << s.global_layers_n
      << ", \"bytes_per_token\": {\"int4\": " << s.kv_global_int4 << ", \"int8\": " << s.kv_global_int8
      << ", \"fp16\": " << s.kv_global_fp16 << "}, \"bytes_per_cell\": {\"int4\": " << s.kv_global_int4
      << ", \"int8\": " << s.kv_global_int8 << "}, \"default\": \"int4\"},\n";
    o << "    \"kv_local\": {\"tiers\": [\"vram\"], \"layers\": " << s.local_layers << ", \"bytes_per_token\": "
      << s.kv_local_per_token << ", \"fixed_bytes\": " << s.kv_local_fixed << ", \"ring_positions\": "
      << (s.window + 16) << ", \"window\": " << s.window << ", \"format\": \"FP16\"},\n";
    o << "    \"drafter_kv\": ";
    if (s.has_drafter) {
        o << "{\"tiers\": [\"vram\"], \"layers\": " << s.d_layers << ", \"bytes_per_token\": "
          << s.drafter_kv_per_token << ", \"fixed_bytes\": " << s.drafter_kv_fixed << ", \"ring_positions\": "
          << s.d_window << ", \"format\": \"FP16\"}";
    } else {
        o << "null";
    }
    o << ",\n";
    o << "    \"drafter_taps\": ";
    if (s.has_drafter) {
        o << "{\"positions\": " << s.d_taps.size() << ", \"hidden\": " << s.embd << ", \"format\": \"FP16\", "
          << "\"bytes_per_pending_position\": " << s.drafter_taps_bytes << ", \"draft\": \"DRAFT-3\"}";
    } else {
        o << "null";
    }
    o << "\n  },\n";
    o << "  \"caps\": {\"read_beside\": true, \"keep_read\": true, \"layer_pause\": true, \"images\": true, "
      << "\"video\": true, \"kv_host_tier\": true, \"parallel\": [\"tp\", \"layer_split\", \"cpu_slice\"], "
      << "\"drafts\": [\"dflash\"], \"turbo\": {}},\n";
    o << "  \"vision\": {\"stream_weights\": true, \"encode_cpu\": true, \"activation_peak_tokens\": 4096, "
      << "\"reservation\": \"none - activations only, counted during an encode (Q9, D-031)\"},\n";
    o << "  \"det\": \"" << json_escape(s.det) << "\",\n";
    o << "  \"answer_reserve\": " << s.answer_reserve << ",\n";
    o << "  \"reasoning_default\": \"" << json_escape(s.reasoning_default) << "\"\n";
    o << "}\n";
    return o.str();
}

} // namespace glimmer::loader