// include/saguaro_qfn/core/geometry.hpp - the model's geometry: one struct for the shape a model file declares and
// the shape the kernels are compiled for.
//
// A model file's geometry is read from its own metadata (`strata::read_geometry`, gguf_reader.hpp), and the
// engine passes that struct everywhere it needs a dimension.  The CUDA/HIP kernels still fix most of these
// numbers at compile time (`constexpr int N = 2560` and the like); `kCompiledGeometry` is that shape, written
// once, and each kernel that pins a number `static_assert`s it against this struct.  So a kernel and this file
// cannot drift apart without the build failing, and a model file of another shape is refused at load with the
// metadata key that differs (`strata::geometry_unsupported`) instead of mis-running.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include "saguaro_qfn/artifact/model_family.hpp"
#include "saguaro_qfn/core/compiled_geo.hpp"

#include <cstdint>

namespace strata::core {

/// Every field is a number a kernel depends on, so a change to the compiled values is a change to a kernel
/// contract and not a tuning knob.  The defaults are Qwen3.8-Flash-Next's (qwen4exp), the shape the kernels
/// are compiled for; the GGUF key each field is read from is named beside it.
struct ModelGeometry {
    int64_t n_embd = 2560;          ///< embedding_length
    int64_t n_layers = 48;          ///< block_count (the trunk; an in-file MTP block is counted in n_mtp_layers)
    int64_t qsa_interval = 4;       ///< full_attention_interval: every 4th layer is full attention, 3, 7, ... 47
    int64_t n_vocab = 248320;       ///< the length of tokenizer.ggml.tokens
    double rms_eps = 1e-6;          ///< attention.layer_norm_rms_epsilon

    // GDN (36 layers)
    int64_t ssm_state_size = 128;        ///< ssm.state_size: the key head width, and the value head width
    int64_t ssm_k_heads = 16;            ///< ssm.group_count
    int64_t ssm_v_heads = 48;            ///< ssm.time_step_rank
    int64_t ssm_d_conv = 4;              ///< ssm.conv_kernel
    int64_t ssm_conv_channels = 10240;   ///< 2*128*16 + 128*48, derived
    int64_t ssm_value_dim = 6144;        ///< ssm.inner_size, 128 * 48

    // QSA (12 layers)
    int64_t n_head = 24;            ///< attention.head_count
    int64_t n_head_kv = 2;          ///< attention.head_count_kv
    int64_t head_dim = 256;         ///< attention.key_length (= attention.value_length)
    int64_t n_rot = 64;             ///< rope.dimension_count: the rotated slice of head_dim and of idx_key_dim
    int64_t idx_q_heads = 4;        ///< attention.indexer.head_count
    int64_t idx_key_dim = 128;      ///< attention.indexer.key_length
    int64_t idx_block = 4;          ///< the non-zero attention.compress_ratios entry: one pooled key per 4 cells
    int64_t idx_top_k = 2048;       ///< attention.indexer.top_k: cells of selection budget

    // gated residual, on every layer
    int64_t hc = 4;                 ///< hyper_connection.count
    int64_t hc_lr = 320;            ///< hyper_connection.low_rank

    // MoE, on every layer
    int64_t n_expert = 512;         ///< expert_count; pruned variants (GSQ-RCO Coder) ship fewer
    int64_t n_expert_used = 10;     ///< expert_used_count
    int64_t n_ff = 640;             ///< expert_feed_forward_length (= expert_shared_feed_forward_length)

    // appended for the model families (Qwen3.6 = qwen35moe); the defaults keep Flash-Next's values
    int64_t n_ff_shexp = 640;       ///< the shared expert's FFN width (qwen4exp: equal to n_ff, read_geometry checks)
    ModelFamily family = ModelFamily::Qwen4Exp;
    int64_t n_mtp_layers = 0;       ///< MTP blocks inside the model file, after the trunk (qwen35moe: blk.40)

    // appended for Qwen4 (qwen4exp at other sizes); read by geometry_from_gguf, not compared by the compiled guard
    int64_t n_ple_layers = 1;       ///< the ple.layers count (Flash-Next 1; Qwen4 files may carry none)
    // the PLE structure the compiled engine fixes (kernels/ngram.hpp); read when the file has PLE
    int64_t ple_layer = 1;          ///< ple.layers[0]
    int64_t ple_ngram = 3;          ///< ple.ngram_size
    int64_t ple_heads_per_ngram = 8;   ///< ple.heads_per_ngram
    int64_t ple_conv = 4;           ///< ple.conv_kernel
    int64_t ple_dim = 160;          ///< embedding_length_per_layer_input (a table row)
    int64_t ple_eos = 248044;       ///< ple.eos_token_id
    double expert_weights_scale = 1.0;   ///< expert_weights_scale (1: the routed weights as the softmax gives them)

    constexpr bool is_dense() const { return n_expert == 0; }                   ///< Qwen4 dense: n_ff is the FFN width

    constexpr bool has_indexer() const { return idx_q_heads > 0; }              ///< false: dense attention only
    constexpr bool has_hyper_connections() const { return hc > 0; }             ///< false: plain pre-norm residual
    constexpr int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

/// Qwen4-35B-A3B as the shipped GGUF gives it (indexer 4 x 128, PLE on layer 1 with row 128, hc_lr 256; the in-file
/// MTP block blk.40 is subtracted from the trunk by the readers, so n_mtp_layers stays 0).
constexpr ModelGeometry qwen4_35b_a3b() {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_value_dim = 128 * 32;
    g.ssm_conv_channels = 2 * 128 * 16 + 128 * 32;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = g.n_ff_shexp = 512;
    g.n_ple_layers = 1;
    g.ple_layer = 1;
    g.ple_dim = 128;
    return g;
}

/// The loaded model's shape (Qwen3.8-Flash-Next's until select_geometry(): one binary runs both, the GPU kernels
/// compiled for each - core/kernel_geo.hpp).  select_geometry() sets it at load from the model file.
inline ModelGeometry kCompiledGeometry{};
inline void select_geometry(bool qwen4) {
    geo::select(qwen4);
    kCompiledGeometry = qwen4 ? qwen4_35b_a3b() : ModelGeometry{};
}

/// The indexer shapes the compiled kernels take: Flash-Next's 128 x 4, and the wide scorer's 256 x {4, 8, 16} and
/// 128 x {8, 16} (kernels/cuda/qsa_select.cu scores_wide, native_qsa_indexer's D = 128 | 256).
constexpr bool compiled_indexer_ok(int64_t dim, int64_t heads) {
    return (dim == 128 && (heads == 4 || heads == 8 || heads == 16)) || (dim == 256 && (heads == 4 || heads == 8 || heads == 16));
}

/// True for the full-attention layers.  `docs/semantics.md` gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and `read_geometry` checks that the two agree.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

}  // namespace strata::core
