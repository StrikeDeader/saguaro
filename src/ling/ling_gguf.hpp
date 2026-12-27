// src/ling/ling_gguf.hpp - a bailingmoe3 GGUF's headers: the file set (whole or in shards), its tensors, its geometry.
// Host code only: the engine's loader and the model host's declaration (models/ling) read the same facts from it.
#pragma once

#include "saguaro/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ling {

struct Config {
    int n_layers = 0;        // trunk blocks (block_count - nextn)
    int n_layer_all = 0;     // including MTP block
    int n_nextn = 0;
    int n_embd = 0, n_head = 0, vocab = 0;
    int ctx_train = 262144;  // bailingmoe3.context_length from GGUF
    int eos_id = -1;
    std::vector<int> stop_ids;  // EOS / EOT ids read from GGUF metadata & vocab
    bool is_stop_id(int tok) const {
        for (int s : stop_ids) if (s == tok) return true;
        return false;
    }
    float eps = 1e-6f;
    bool kda[64] = {};       // head_count_kv[il] == 0
    int d_conv = 0, kda_head = 0;
    float kda_lb = 0.0f;
    int kv_lora = 0, n_rot = 0, qk_head = 0, v_head = 0, qk_nope = 0;
    float rope_base = 0.0f;
    int n_expert = 0, n_used = 0, n_group = 0, n_group_used = 0;
    int n_ff = 0, n_ff_exp = 0, n_ff_shexp = 0, n_dense_lead = 0;
    float w_scale = 0.0f;
    bool w_norm = false;
    float clamp_exp[64] = {}, clamp_shexp[64] = {};
    int d_inner() const { return n_head * kda_head; }
};

// A GGUF whole or in llama.cpp's shards (NAME-00001-of-0000N.gguf ...): the tensors of every shard in one list, each
// read from the shard that holds it; metadata from the first shard.  Any shard's name opens the whole set; each shard's
// split.no / split.count must agree with its name, and the tensor names must be unique across the set.
class GgufSet {
public:
    explicit GgufSet(const std::string& path) {
        namespace fs = std::filesystem;
        const fs::path p(path);
        const std::string base = p.filename().string();
        static const std::regex shard_re(R"(^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf$)");
        std::smatch m;
        int n = 1;
        if (std::regex_match(base, m, shard_re)) {
            const int no = std::stoi(m[2].str());
            n = std::stoi(m[3].str());
            if (n < 1 || no < 1 || no > n)
                throw std::runtime_error("GGUF: " + base + ": shard " + m[2].str() + " of " + m[3].str() + " is out of range");
            for (int i = 1; i <= n; ++i) {
                char tail[32];
                std::snprintf(tail, sizeof tail, "-%05d-of-%05d.gguf", i, n);
                paths_.push_back((p.parent_path() / (m[1].str() + tail)).string());
            }
        } else {
            paths_.push_back(path);
        }
        size_t total = 0;
        for (size_t f = 0; f < paths_.size(); ++f) {
            if (n > 1 && !fs::exists(paths_[f]))
                throw std::runtime_error("GGUF: shard " + std::to_string(f + 1) + " of " + std::to_string(n) +
                                         " is missing: " + paths_[f]);
            files_.push_back(std::make_unique<maya::GgufFile>(paths_[f]));
            const maya::MetaValue* sc = files_.back()->get("split.count");
            const maya::MetaValue* sn = files_.back()->get("split.no");
            const uint64_t count = (sc != nullptr && sc->is_num()) ? sc->u : 1;
            const uint64_t no = (sn != nullptr && sn->is_num()) ? sn->u : 0;
            if (count != (uint64_t) n || no != (uint64_t) f)
                throw std::runtime_error("GGUF: " + paths_[f] + ": its split metadata says shard " + std::to_string(no + 1) +
                                         " of " + std::to_string(count) + ", its name shard " + std::to_string(f + 1) +
                                         " of " + std::to_string(n) +
                                         (n == 1 && count > 1 ? " (open a split model by its -NNNNN-of-NNNNN.gguf name)" : ""));
            total += files_.back()->tensors().size();
        }
        all_.reserve(total);
        owner_.reserve(total);
        for (size_t f = 0; f < files_.size(); ++f)
            for (const auto& t : files_[f]->tensors()) {
                if (!index_.emplace(t.name, all_.size()).second)
                    throw std::runtime_error("GGUF: tensor " + t.name + " appears twice (" + paths_[f] + ")");
                all_.push_back(t);
                owner_.push_back((int) f);
            }
        const maya::MetaValue* tc = files_[0]->get("split.tensors.count");
        if (tc != nullptr && tc->is_num() && tc->u != (uint64_t) all_.size())
            throw std::runtime_error("GGUF: the shards hold " + std::to_string(all_.size()) + " tensors, split.tensors.count says " +
                                     std::to_string(tc->u));
    }
    const std::vector<maya::TensorInfo>& tensors() const { return all_; }
    const uint8_t* tensor_data(const maya::TensorInfo& t) const { return files_[(size_t) file_of(t)]->tensor_data(t); }
    uint64_t tensor_file_offset(const maya::TensorInfo& t) const {
        return files_[(size_t) file_of(t)]->data_start() + t.offset;
    }
    int file_of(const maya::TensorInfo& t) const {
        const auto it = index_.find(t.name);
        if (it == index_.end()) throw std::runtime_error("GGUF: " + t.name + ": not a tensor of this file set");
        return owner_[it->second];
    }
    const std::vector<std::string>& paths() const { return paths_; }
    const maya::MetaValue* get(const std::string& key) const { return files_[0]->get(key); }
    bool get_full(const std::string& key, maya::MetaValue& out) const { return files_[0]->get_full(key, out); }

private:
    std::vector<std::unique_ptr<maya::GgufFile>> files_;
    std::vector<std::string> paths_;
    std::vector<maya::TensorInfo> all_;
    std::vector<int> owner_;
    std::unordered_map<std::string, size_t> index_;
};

// ------------------------------ metadata ------------------------------

inline double req_num(const GgufSet& g, const std::string& key) {
    const maya::MetaValue* v = g.get(key);
    if (v == nullptr || !v->is_num()) throw std::runtime_error("GGUF: missing key " + key);
    return v->num();
}

inline double opt_num(const GgufSet& g, const std::string& key, double dflt) {
    const maya::MetaValue* v = g.get(key);
    return v != nullptr && v->is_num() ? v->num() : dflt;
}

inline std::vector<double> get_array(const GgufSet& g, const std::string& key, bool required) {
    maya::MetaValue v;
    if (!g.get_full(key, v)) {
        if (required) throw std::runtime_error("GGUF: missing key " + key);
        return {};
    }
    std::vector<double> out;
    out.reserve((size_t) v.count);
    for (const auto& e : v.items) out.push_back(e.num());
    if ((int64_t) out.size() != (int64_t) v.count) throw std::runtime_error("GGUF: could not read all of " + key);
    return out;
}

inline Config parse_config(const GgufSet& g) {
    const std::string a = "bailingmoe3.";
    Config c;
    c.n_layer_all = (int) req_num(g, a + "block_count");
    c.n_nextn = (int) opt_num(g, a + "nextn_predict_layers", 0);
    c.n_layers = c.n_layer_all - c.n_nextn;
    if (c.n_layers < 1 || c.n_layers > 64) throw std::runtime_error("GGUF: implausible block_count");
    c.n_embd = (int) req_num(g, a + "embedding_length");
    c.n_head = (int) req_num(g, a + "attention.head_count");
    const std::vector<double> kv = get_array(g, a + "attention.head_count_kv", true);
    if ((int) kv.size() != c.n_layer_all) throw std::runtime_error("GGUF: head_count_kv not per block");
    for (int il = 0; il < c.n_layers; ++il) c.kda[il] = kv[(size_t) il] == 0.0;
    c.eps = (float) req_num(g, a + "attention.layer_norm_rms_epsilon");
    c.kv_lora = (int) req_num(g, a + "attention.kv_lora_rank");
    c.qk_head = (int) req_num(g, a + "attention.key_length_mla");
    c.v_head = (int) req_num(g, a + "attention.value_length_mla");
    c.n_rot = (int) req_num(g, a + "rope.dimension_count");
    c.qk_nope = c.qk_head - c.n_rot;
    c.rope_base = (float) req_num(g, a + "rope.freq_base");
    if ((int) req_num(g, a + "attention.key_length") != c.kv_lora + c.n_rot)
        throw std::runtime_error("GGUF: attention.key_length != kv_lora_rank + rope dims");
    c.d_conv = (int) req_num(g, a + "ssm.conv_kernel");
    c.kda_head = (int) req_num(g, a + "kda.head_dim");
    c.kda_lb = (float) req_num(g, a + "kda.gate_lower_bound");
    if (opt_num(g, a + "kda.safe_gate", 1) == 0.0 || c.kda_lb >= 0.0f)
        throw std::runtime_error("GGUF: bailingmoe3 needs the safe KDA gate with a negative lower bound");
    c.n_expert = (int) req_num(g, a + "expert_count");
    c.n_used = (int) req_num(g, a + "expert_used_count");
    c.n_group = (int) opt_num(g, a + "expert_group_count", 0);
    c.n_group_used = (int) opt_num(g, a + "expert_group_used_count", 0);
    if ((int) req_num(g, a + "expert_gating_func") != 2)
        throw std::runtime_error("GGUF: only sigmoid gating (expert_gating_func 2) is implemented");
    c.n_ff = (int) req_num(g, a + "feed_forward_length");
    c.n_ff_exp = (int) req_num(g, a + "expert_feed_forward_length");
    c.n_ff_shexp = (int) opt_num(g, a + "expert_shared_feed_forward_length", 0);
    if (c.n_ff_shexp == 0)
        c.n_ff_shexp = c.n_ff_exp * std::max(1, (int) req_num(g, a + "expert_shared_count"));
    c.n_dense_lead = (int) req_num(g, a + "leading_dense_block_count");
    c.w_scale = (float) opt_num(g, a + "expert_weights_scale", 0.0);
    c.w_norm = opt_num(g, a + "expert_weights_norm", 0) != 0.0;
    c.ctx_train = (int) opt_num(g, a + "context_length", 262144);
    c.eos_id = (int) opt_num(g, "tokenizer.ggml.eos_token_id", -1);
    auto add_stop = [&](int id) {
        if (id >= 0 && std::find(c.stop_ids.begin(), c.stop_ids.end(), id) == c.stop_ids.end())
            c.stop_ids.push_back(id);
    };
    add_stop(c.eos_id);
    add_stop((int) opt_num(g, "tokenizer.ggml.eot_token_id", -1));
    const std::vector<double> ce = get_array(g, a + "swiglu_clamp_exp", false);
    const std::vector<double> cs = get_array(g, a + "swiglu_clamp_shexp", false);
    if ((!ce.empty() && (int) ce.size() != c.n_layer_all) || (!cs.empty() && (int) cs.size() != c.n_layer_all))
        throw std::runtime_error("GGUF: swiglu_clamp_* not per block");
    for (int il = 0; il < c.n_layer_all && il < 64; ++il) {
        c.clamp_exp[il] = ce.empty() ? 0.0f : (float) ce[(size_t) il];
        c.clamp_shexp[il] = cs.empty() ? 0.0f : (float) cs[(size_t) il];
    }
    return c;
}

inline size_t tensor_bytes(const maya::TensorInfo& t) {
    int be = 0, bb = 0;
    if (!maya::block_geometry(t.type, be, bb)) throw std::runtime_error("GGUF: unknown type in " + t.name);
    const uint64_t n = t.elements();
    if (n % (uint64_t) be != 0) throw std::runtime_error("GGUF: ragged tensor " + t.name);
    return (size_t) (n / (uint64_t) be) * (size_t) bb;
}

inline void expect_shape(const maya::TensorInfo& t, std::initializer_list<int64_t> ne) {
    size_t i = 0;
    for (int64_t d : ne) {
        const int64_t have = i < t.shape.size() ? (int64_t) t.shape[i] : 1;
        if (d >= 0 && have != d) throw std::runtime_error("GGUF: " + t.name + ": unexpected shape");
        ++i;
    }
}

}  // namespace ling
