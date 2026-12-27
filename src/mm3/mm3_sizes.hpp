// src/mm3/mm3_sizes.hpp - what a pack's tensors take on a GPU, read from tensors.txt alone (no GPU): the engine's own
// placement (mm3_model.cu) and the model host's declaration (models/mm3) count by the same functions.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "mm3_env.hpp"
#include "mm3_geo.hpp"
#include "mm3_pack.hpp"

namespace mm3 {

constexpr size_t kAlign = 256;
inline size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

inline const std::string P = "language_model.model.";

/// The runs a query's kept blocks are attended in (SAGUARO_MM3_ATTN_SPLIT, 16 by default; at most the kept blocks).
inline int attn_splits_of(const Geo& g) {
    const char* v = env("MM3_ATTN_SPLIT");
    return std::min(v ? std::max(1, std::atoi(v)) : 16, g.topk);
}

/// The pack's format: a GGUF's (tools/mm3/pack_gguf.py), else EXL3.
inline bool is_gguf(const Pack& pk) { return pk.str("format") == "gguf"; }

// whether an indexer projection stays in its Q8_0 blocks on the device (a GGUF's [n][dim] Q8_0 rows)
inline bool q8_index(const Pack& pk, const Geo& g, const std::string& name) {
    const Tensor* t = pk.get(name);
    return is_gguf(pk) && t != nullptr && t->dtype == "Q8_0" && t->shape.size() == 2 && t->shape[1] == g.dim &&
           g.dim % 32 == 0 && t->bytes == (uint64_t) t->shape[0] * (uint64_t) (g.dim / 32) * 34u;
}

// a layer's dense tensors' bytes in VRAM (the EXL3 matrices as stored, the F32 / BF16 vectors and matrices as F32),
// its routed experts left out
inline size_t dense_bytes(const Pack& pk, const Geo& g, int li) {
    const std::string pre = P + "layers." + std::to_string(li) + ".";
    size_t b = 0;
    for (auto it = pk.t.lower_bound(pre); it != pk.t.end() && it->first.compare(0, pre.size(), pre) == 0; ++it) {
        if (it->first.find(".experts.") != std::string::npos) continue;
        const Tensor& x = it->second;
        // (a GGUF's Q8_0 indexer projections: kept as stored where q8_index takes them, else F32 on the device; its
        //  other block types as stored)
        const bool q8f = x.dtype == "Q8_0" && it->first.find(".index_") != std::string::npos && !q8_index(pk, g, it->first);
        b += x.dtype == "BF16" || x.dtype == "F16" ? 2 * x.bytes : q8f ? x.bytes / 34 * 128 : x.bytes;
    }
    return b;
}

// a layer's expert blob (the plan's estimate before expert_layout reads it): EXL3's three trellises with their
// scales, a GGUF's three matrices aligned
inline size_t blob_estimate(const Pack& pk, int li) {
    const std::string E = P + "layers." + std::to_string(li) + ".block_sparse_moe.experts.0.";
    if (is_gguf(pk)) {
        size_t b = 0;
        for (const char* r : {"w1", "w3", "w2"})
            if (const Tensor* t = pk.get(E + r + ".weight")) b += up(t->bytes);
        return b;
    }
    const Tensor* t = pk.get(E + "w1.trellis");
    return t ? (size_t) (3.0 * (double) t->bytes * 1.02) : 0;
}

/// The layers over the GPUs in order: w a layer's need, cap a GPU's room -> each layer's GPU (its middle against the
/// rooms' running sum, so every GPU keeps about the same share of its memory over).
inline std::vector<int> split_layers(const std::vector<double>& w, const std::vector<double>& cap) {
    double total = 0, wsum = 0, acc = 0, wacc = 0;
    for (double c : cap) total += c;
    for (double x : w) wsum += x;
    std::vector<int> dev(w.size(), 0);
    size_t di = 0;
    for (size_t li = 0; li < w.size(); ++li) {
        const double mid = (wacc + 0.5 * w[li]) / wsum * total;
        wacc += w[li];
        while (di + 1 < cap.size() && acc + cap[di] < mid) acc += cap[di++];
        dev[li] = (int) di;
    }
    return dev;
}

}  // namespace mm3
