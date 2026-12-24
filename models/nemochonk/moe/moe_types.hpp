// models/nemochonk/moe/moe_types.hpp - NemoChonk (Mistral 5 Nano) MoE, jobs N0.7 / N0.7b: the layer's geometry,
// weight pointers and results, shared by the CPU core (moe.hpp), the device kernels (moe_gpu.cu) and the buffer
// plan (moe_buffers.hpp).  The numerics these feed are held to tools/nemochonk/ref.py's Model.moe against
// llama.cpp 3ea58b12 (the goldens).  The expert variants are the published files' own: MXFP4 and Q2_K (the
// manager amendment 12-19: no IQ2_M file is published; Q2_K is ggml-org's small file's expert type) and
// unsloth's UD-IQ2_XXS / UD-IQ3_XXS expert types IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS (job N0.7b; the
// type mix per layer is ref/ud-iq2xxs-header.txt, and ggml-cpu's dispatch gives all five Q8_K activations),
// and the UD-Q4_K_XL file's K-quants Q4_K / Q5_K / Q6_K (N1.1; Q8_K activations too).  nc-gl-quant-types adds
// unsloth UD-IQ3_XXS's Q3_K experts and the UD-IQ2_XXS file's two IQ4_XS dense tensors (both take Q8_K
// activations; IQ4_XS is what the dense path - mat_supported - reads off moe::type_supported).
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace nemochonk::moe {

// the ggml type ids this library reads (the GGUF's tensor types; ggml-common.h's enums)
enum : uint32_t {
    kTypeF32 = 0,
    kTypeF16 = 1,
    kTypeQ8_0 = 8,
    kTypeQ2_K = 10,
    kTypeQ3_K = 11,
    kTypeQ4_K = 12,
    kTypeQ5_K = 13,
    kTypeQ6_K = 14,
    kTypeIQ2_XXS = 16,
    kTypeIQ2_XS = 17,
    kTypeIQ3_XXS = 18,
    kTypeIQ1_S = 19,
    kTypeIQ3_S = 21,
    kTypeIQ2_S = 22,
    kTypeIQ4_XS = 23,
    kTypeBF16 = 30,
    kTypeMXFP4 = 39,
};

// ggml's block sizes (cross-checked against sizeof(block_mxfp4 / block_q8_0 / block_iq3_s / block_q2_K /
// block_iq2_xxs / block_iq2_xs / block_iq2_s / block_iq3_xxs / block_iq1_s / block_q3_K / block_iq4_xs) by
// the parity test)
constexpr size_t kQK_MXFP4 = 32, kQK_Q8_0 = 32, kQK_IQ3_S = 256, kQK_Q2_K = 256, kQK_IQ2_XXS = 256,
                kQK_IQ2_XS = 256, kQK_IQ3_XXS = 256, kQK_IQ1_S = 256, kQK_IQ2_S = 256, kQK_Q3_K = 256,
                kQK_IQ4_XS = 256, kQK_K = 256;
constexpr size_t kBytesPerBlockMXFP4 = 17, kBytesPerBlockQ8_0 = 34, kBytesPerBlockIQ3_S = 110,
                kBytesPerBlockQ2_K = 84, kBytesPerBlockIQ2_XXS = 66, kBytesPerBlockIQ2_XS = 74,
                kBytesPerBlockIQ3_XXS = 98, kBytesPerBlockIQ1_S = 50, kBytesPerBlockIQ2_S = 82,
                kBytesPerBlockQ3_K = 110, kBytesPerBlockIQ4_XS = 136, kBytesPerBlockQ4_K = 144,
                kBytesPerBlockQ5_K = 176, kBytesPerBlockQ6_K = 210;

inline bool type_supported(uint32_t t) {
    return t == kTypeF32 || t == kTypeF16 || t == kTypeBF16 || t == kTypeQ8_0 || t == kTypeMXFP4 ||
           t == kTypeIQ3_S || t == kTypeQ2_K || t == kTypeIQ2_XXS || t == kTypeIQ2_XS || t == kTypeIQ3_XXS ||
           t == kTypeIQ1_S || t == kTypeIQ2_S || t == kTypeQ3_K || t == kTypeIQ4_XS || t == kTypeQ4_K ||
           t == kTypeQ5_K || t == kTypeQ6_K;
}

// the column cut's block width: the values one block of the ggml type carries - 1 for the element-wise
// types (F32 / F16 / BF16), the format's block for the quantised ones (Q8_0 / MXFP4's 32, the K-quants'
// and IQ's 256).  Exactly the types row_bytes carries rows for (type_supported); 0 for any other.
inline size_t block_width(uint32_t type) {
    switch (type) {
    case kTypeF32:
    case kTypeF16:
    case kTypeBF16: return 1;
    case kTypeQ8_0: return kQK_Q8_0;
    case kTypeMXFP4: return kQK_MXFP4;
    case kTypeIQ3_S: return kQK_IQ3_S;
    case kTypeQ2_K: return kQK_Q2_K;
    case kTypeIQ2_XXS: return kQK_IQ2_XXS;
    case kTypeIQ2_XS: return kQK_IQ2_XS;
    case kTypeIQ3_XXS: return kQK_IQ3_XXS;
    case kTypeIQ1_S: return kQK_IQ1_S;
    case kTypeIQ2_S: return kQK_IQ2_S;
    case kTypeQ3_K: return kQK_Q3_K;
    case kTypeIQ4_XS: return kQK_IQ4_XS;
    case kTypeQ4_K: return kQK_K;
    case kTypeQ5_K: return kQK_K;
    case kTypeQ6_K: return kQK_K;
    default: return 0;
    }
}

// bytes a row of n values takes (n a multiple of the format's block; 0 = unsupported or n 0)
inline size_t row_bytes(uint32_t type, size_t n) {
    switch (type) {
    case kTypeF32: return n * 4;
    case kTypeF16:
    case kTypeBF16: return n * 2;
    case kTypeQ8_0: return n / kQK_Q8_0 * kBytesPerBlockQ8_0;
    case kTypeMXFP4: return n / kQK_MXFP4 * kBytesPerBlockMXFP4;
    case kTypeIQ3_S: return n / kQK_IQ3_S * kBytesPerBlockIQ3_S;
    case kTypeQ2_K: return n / kQK_Q2_K * kBytesPerBlockQ2_K;
    case kTypeIQ2_XXS: return n / kQK_IQ2_XXS * kBytesPerBlockIQ2_XXS;
    case kTypeIQ2_XS: return n / kQK_IQ2_XS * kBytesPerBlockIQ2_XS;
    case kTypeIQ3_XXS: return n / kQK_IQ3_XXS * kBytesPerBlockIQ3_XXS;
    case kTypeIQ1_S: return n / kQK_IQ1_S * kBytesPerBlockIQ1_S;
    case kTypeIQ2_S: return n / kQK_IQ2_S * kBytesPerBlockIQ2_S;
    case kTypeQ3_K: return n / kQK_Q3_K * kBytesPerBlockQ3_K;
    case kTypeIQ4_XS: return n / kQK_IQ4_XS * kBytesPerBlockIQ4_XS;
    case kTypeQ4_K: return n / kQK_K * kBytesPerBlockQ4_K;
    case kTypeQ5_K: return n / kQK_K * kBytesPerBlockQ5_K;
    case kTypeQ6_K: return n / kQK_K * kBytesPerBlockQ6_K;
    default: return 0;
    }
}

// PLAN-nc-tp-col-cut's one question: can this tensor's columns [col0, col0 + ncols) be cut - gathered
// whole by a tensor-parallel group's member?  A tp=N group's member range is [rank * in/N, + in/N)
// (nc_tp_plan's o / f cut: the o_proj's input columns, the dense FFN down's input columns), so the
// planner asks col_cut_ok of that range before it chooses a pair, and nc_model.cpp's cut_cols asks it
// of the plan's own range as its last guard.  The gather takes whole blocks of the ggml type (the
// element-wise types' block is one value; Q8_0 / MXFP4's 32; the K-quants' and IQ's 256 - block_width):
// false when the type has no rows, the range is empty or past the row, or either end is not a whole
// number of blocks.
inline bool col_cut_ok(uint32_t type, int64_t in, int64_t col0, int64_t ncols) {
    const size_t qk = block_width(type);
    if (qk == 0 || in <= 0 || col0 < 0 || ncols <= 0 || col0 + ncols > in) return false;
    return col0 % (int64_t) qk == 0 && ncols % (int64_t) qk == 0;
}

// The same question for a row cut (cut_rows takes the rows whole): the type must have rows and the row's
// width must be a whole number of its blocks for the row stride (row_bytes) to be exact.
inline bool rows_cut_ok(uint32_t type, int64_t in) {
    const size_t qk = block_width(type);
    return qk > 0 && in > 0 && in % (int64_t) qk == 0;
}

struct LayerParams {
    uint32_t dim = 0;      // E: the hidden size (3072 nano, 128 tiny)
    uint32_t latent = 0;   // the routed experts' latent (768 nano, 64 tiny)
    uint32_t ffn = 0;      // the experts' / shared expert's inner size (4096 / 96; 3072 shared = dim)
    uint32_t experts = 0;  // n_expert (512 / 16)
    uint32_t top_k = 0;    // experts per token (10 / 4)
    float routed_scale = 3.16f;
    bool renorm = true;    // NORMALIZED_SIGMOID: the picked probs renormalise (clamp 2^-14) before the scale
    float clamp = 16.0f;   // squared_relu_tanh_clamp_scale (params.json; not a GGUF key - the loader sources it)
    float eps = 1e-5f;     // attention.layer_norm_rms_epsilon
    bool bias_in_score_space = true;   // Nano routes in "score" space (probs + bias); Flash's "logit" space adds to the logits
};

// one MoE layer.  The 2-D weights are (out, in) rows in numpy order; the expert tensors are expert-major 3-D
// (up: n_expert x ffn rows of latent, down: n_expert x latent rows of ffn), raw GGUF bytes as they are in the
// file.  bias and routed_norm are 1-D and F32 in every published layout; the caller hands them as float.
struct Layer {
    LayerParams p;
    uint32_t t_gate = kTypeF32, t_lat_down = kTypeF32, t_lat_up = kTypeF32, t_sh_up = kTypeF32,
        t_sh_down = kTypeF32, t_up = kTypeMXFP4, t_down = kTypeMXFP4;
    const uint8_t *gate = nullptr, *lat_down = nullptr, *lat_up = nullptr, *sh_up = nullptr, *sh_down = nullptr,
        *up = nullptr, *down = nullptr;
    const float *bias = nullptr, *routed_norm = nullptr;
};

// every seam the goldens carry for one MoE block (T rows; mtp blocks run T-1)
struct MoeResult {
    std::vector<float> logits;    // (T, experts): gate_inp . routed
    std::vector<float> probs;     // (T, experts): sigmoid(logits)
    std::vector<float> sel;       // (T, experts): the pick scores (probs or logits + bias)
    std::vector<int32_t> ids;     // (T, top_k): the picks, ascending
    std::vector<float> weights;   // (T, top_k): the routed weights
    std::vector<float> margin;    // (T): the k-th vs (k+1)-th pick score gap (the near-tie diagnostic)
    std::vector<float> latent;    // (T, latent): latent_down . routed
    std::vector<float> acc;       // (T, latent): the weighted expert slots summed
    std::vector<float> routed;    // (T, latent): rms_norm(acc, ffn_routed_norm)
    std::vector<float> shared;    // (T, dim): the shared expert on x
    std::vector<float> y;         // (T, dim): shared + latent_up . routed
};

}  // namespace nemochonk::moe