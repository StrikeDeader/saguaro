// include/saguaro/core/glm_pack_index.hpp - what a GLM pack folder says before anything is loaded, in the engine's own
// rules: the shards it serves from, a dense row's bytes on a card, an expert slot's stride, the split of the layers by
// memory. Host code, no device: src/core/glm_model.cu and the model host's plan (models/glm/glm_pack.hpp) both use it.
#pragma once

#include "saguaro/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace maya::core {

// the GGUF shards a pack serves from, in order: native_experts.txt's header names shard 1 (they sit NEXT TO the pack;
// the siblings follow its -NNNNN-of-MMMMM pattern)
inline bool pack_shard_names(const std::string& pack_dir, std::vector<std::string>& shard_names, std::string& err) {
    shard_names.clear();
    std::ifstream ne(pack_dir + "/native_experts.txt");
    if (!ne) {
        err = "pack: cannot open " + pack_dir + "/native_experts.txt";
        return false;
    }
    std::string line;
    while (std::getline(ne, line)) {
        if (line.rfind("#", 0) == 0 && line.find("absolute offsets in ") != std::string::npos) {
            const std::string key = "absolute offsets in ";
            const size_t a = line.find(key) + key.size();
            const size_t b = line.find(',', a);
            shard_names.push_back(line.substr(a, b == std::string::npos ? line.size() : b - a));
        }
    }
    if (shard_names.empty()) {
        err = "pack: native_experts.txt names no source shards";
        return false;
    }
    // the header names only shard 1; the siblings follow the -NNNNN-of-MMMMM pattern
    const std::string first = shard_names[0];
    const size_t of = first.find("-of-");
    if (of != std::string::npos) {
        const size_t sdash = first.rfind("-", of - 1);   // the dash that starts this shard's number
        const std::string stem = first.substr(0, sdash);
        const int total = std::atoi(first.c_str() + of + 4);
        shard_names.clear();
        for (int i = 1; i <= total; ++i) {
            char buf[512];
            std::snprintf(buf, sizeof(buf), "%s-%05d-of-%05d.gguf", stem.c_str(), i, total);
            shard_names.push_back(buf);
        }
    }
    return true;
}

// `weight_bytes(type, n_in, n_out)`: a quantized matrix's bytes as the kernels take it (native_mmvq_weight_bytes)
template <class WeightBytes>
uint64_t glm_pack_row_vram(const std::string& name, const std::string& kind, const maya::TensorInfo* t, bool fast,
                           WeightBytes&& weight_bytes, std::string* how = nullptr) {
    if (fast && name == "token_embd.weight") return 0;
    if (fast && kind == "4" && t->elements() >= 65536) {
        if (how) *how = " bf16";
        return ((uint64_t) t->elements() * 2 + 255u) & ~(uint64_t) 255u;
    }
    if (kind != "0" || name == "attn_k_b.weight" || name == "attn_v_b.weight") {
        if (how) *how = " f32";
        return ((uint64_t) t->elements() * 4 + 255u) & ~(uint64_t) 255u;
    }
    if (how) *how = " q" + std::to_string((int) t->type);
    return (weight_bytes((int) t->type, (int) t->shape[0], (int) t->shape[1]) + 255u) &
           ~(uint64_t) 255u;
}

// An expert slot's stride: whole ggml blocks of both types (b1: gate/up, b2: down), so the prompt path multiplies the
// pool in place.
inline size_t expert_stride(size_t blob, size_t b1, size_t b2) {
    size_t a = 16;
    if (b1 > 0) a = std::lcm(a, b1);
    if (b2 > 0) a = std::lcm(a, b2);
    return (blob + a - 1) / a * a;
}

// The first layer of each later card: the layers' bytes shared out as the cards' room is.
inline std::vector<int> glm_proportional_bounds(const std::vector<double>& cost, const std::vector<double>& cap) {
    const int n_layers = (int) cost.size();
    const int n = (int) cap.size();
    std::vector<double> cum((size_t) n_layers + 1, 0.0);
    for (int l = 0; l < n_layers; ++l) cum[(size_t) l + 1] = cum[(size_t) l] + cost[(size_t) l];
    const double cap_sum = std::accumulate(cap.begin(), cap.end(), 0.0);
    std::vector<int> bounds;
    double cap_before = 0;
    for (int i = 0; i + 1 < n; ++i) {
        cap_before += cap[(size_t) i];
        const double target = cum[(size_t) n_layers] * cap_before / cap_sum;
        const int lo = bounds.empty() ? 1 : bounds.back() + 1, hi = n_layers - (n - 1 - i);
        int best = lo;
        for (int l = lo; l <= hi; ++l)
            if (std::fabs(cum[(size_t) l] - target) < std::fabs(cum[(size_t) best] - target)) best = l;
        bounds.push_back(best);
    }
    return bounds;
}

}  // namespace maya::core
