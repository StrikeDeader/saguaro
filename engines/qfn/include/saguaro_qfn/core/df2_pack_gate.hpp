// include/saguaro_qfn/core/df2_pack_gate.hpp - the DFlash2 drafter's pack gate and the block's geometry arithmetic, as pure
// functions of the pack's geometry - no CUDA - so a CPU test pins them without a card (the tap_split.hpp / df2_head_q4.hpp
// pattern).  The loader (core/dflash2.cpp) checks a pack against df2_pack_gate_ok before it tiles or captures anything, the
// attention's group mapping is df2_groups / df2_groups_per_kv / df2_kv_head / df2_query_head (the df2_attention launch reads
// the first three, attn_part_kernel / attn_merge_kernel the last), and df2_conv_stride is the two convolutions' dynamic-
// projection width.  The Flash-Next (32:8 heads, hidden 2560, inter 7680) and the Qwen4-35B-A3B (16:2, 2048, 6144) packs
// both pass; df2_pack_gate_test pins the malformed shapes failing with the right reason and the mapping decoding every
// group to its (KV head, query head) for both.
#pragma once

#include "saguaro_qfn/kernels/dflash2.hpp"   // kDf2Hd / kDf2TopK / kDf2Rows: the kernels' own constants (dependency-free)

#include <algorithm>
#include <climits>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

/// The pack's geometry, as load() reads it from the index's cfg lines (the kernels run the block at these widths).
struct Df2PackGeometry {
    int n = 0;              ///< hidden (n_embd)
    int layers = 0;         ///< the drafter's transformer layers
    int q_heads = 0;        ///< query heads
    int kv_heads = 0;       ///< key/value heads
    int head_dim = 0;       ///< the per-head dim (the kernels' 128)
    int inter = 0;          ///< the MLP's intermediate
    int group = 0;          ///< the convolution's group size
    int window = 0;         ///< the attention's sliding window
    int rank = 0;           ///< the candidate selector's rank
    int conv_kernel = 0;    ///< the convolution's taps
    int block = 0;          ///< the block's rows (the anchor + the masks)
    int top_k = 0;          ///< the selector's top-k
    int64_t vocab = 0;      ///< the draft vocabulary's size
    int64_t mask_token = 0;
    std::vector<int> taps;  ///< the target layers read, in order
};

/// The two convolutions' dynamic projections: 2 taps x 2 convolutions x (n / group) groups (0 when group is not positive,
/// so a caller that has not gated yet never divides by zero).
inline int df2_conv_stride(int n, int group) { return group > 0 ? 4 * (n / group) : 0; }

/// The GQA contract the attention's groups of four query heads need: at least four query heads, a multiple of four, at
/// least one KV head, and whole groups per KV head ((q_heads / 4) a multiple of kv_heads).
inline bool df2_gqa_ok(int q_heads, int kv_heads) {
    return q_heads >= 4 && q_heads % 4 == 0 && kv_heads >= 1 && (q_heads / 4) % kv_heads == 0;
}

/// The attention's groups: one block per group of four query heads (the launch's grid x).
inline int df2_groups(int q_heads) { return q_heads / 4; }
/// The query groups one KV head serves (attn_part_kernel's groups_per_kv).
inline int df2_groups_per_kv(int q_heads, int kv_heads) { return df2_groups(q_heads) / kv_heads; }
/// The KV head a query group reads (attn_part_kernel's kvh = qgroup / groups_per_kv).
inline int df2_kv_head(int qgroup, int q_heads, int kv_heads) { return qgroup / df2_groups_per_kv(q_heads, kv_heads); }
/// The query head a group's g-th query is (the Q load and the merge's quant block read qgroup * 4 + g).
inline int df2_query_head(int qgroup, int g) { return qgroup * 4 + g; }

/// The pack's geometry against the kernels' constraints - the tiled GEMM's 512-wide reduction and 16-row outputs, the
/// attention's groups of four query heads, the grouped convolution - and the pack's own block / conv / selector constants.
/// `ring_slots` is the drafter's K/V ring (Dflash2Drafter::kRing): the window must leave its 16-slot slack for the rows a
/// rejection writes ahead.  Returns true when the geometry is supported; `why` gets the first reason it is not.
inline bool df2_pack_gate_ok(const Df2PackGeometry& g, int ring_slots, std::string& why) {
    if (g.taps.empty()) {
        why = "the pack names no target tap layers";
        return false;
    }
    std::vector<int> sorted = g.taps;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.front() < 0 || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        why = "target tap layers must be distinct and nonnegative";
        return false;
    }
    if (g.head_dim != kernels::kDf2Hd) {
        why = "head dim must be 128";
        return false;
    }
    if (g.layers < 1 || g.layers > 8) {
        why = "the drafter must have 1..8 layers";
        return false;
    }
    if (!df2_gqa_ok(g.q_heads, g.kv_heads)) {
        why = "query heads must be a multiple of four with whole groups per KV head";
        return false;
    }
    if ((int64_t) g.q_heads + g.kv_heads > 65535) {
        why = "too many attention heads";
        return false;
    }
    if (g.n < 512 || g.n > 3072 || g.n % 512) {
        why = "hidden must be a multiple of 512 in 512..3072";
        return false;
    }
    if (g.inter <= 0 || g.inter > INT_MAX / 2 || g.inter % 512) {
        why = "intermediate must be a positive multiple of 512";
        return false;
    }
    if (g.group <= 0 || g.n % g.group || df2_conv_stride(g.n, g.group) % 16) {
        why = "the convolution group must divide hidden with a 16-wide projection";
        return false;
    }
    if (g.window < 1 || g.window > ring_slots - 16) {
        why = "the window must fit the ring with its 16-slot slack";
        return false;
    }
    if (g.block != kernels::kDf2Rows) {
        why = "the block must be 8 rows";
        return false;
    }
    if (g.conv_kernel != 2) {
        why = "the convolution must be 2 taps";
        return false;
    }
    if (g.top_k != kernels::kDf2TopK) {
        why = "the selector's top-k must be 16";
        return false;
    }
    if (g.rank != 256) {
        why = "the selector's rank must be 256";
        return false;
    }
    if (g.vocab <= 0 || g.vocab > INT_MAX) {
        why = "the draft vocabulary is out of range";
        return false;
    }
    if (g.mask_token < 0 || g.mask_token >= g.vocab) {
        why = "the mask token is outside the vocabulary";
        return false;
    }
    return true;
}

}  // namespace strata::core