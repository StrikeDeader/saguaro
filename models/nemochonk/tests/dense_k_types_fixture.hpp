// models/nemochonk/tests/dense_k_types_fixture.hpp - the committed fixture for the dense-type loader check
// (PLAN-nc-dense-k-types step 1): the dense tensor (name, ggml type) lists of the six published NemoChonk
// files the quant menu offers - the four unsloth UD files and the two ggml-org ones - names and types only,
// no weights.  The dense tensors are the ones nc_model.cpp's `mat` lambda uploads and ops::matmul runs
// (the attn / ffn projections, the indexer's, the head's output.weight and the token embedding); the routed
// experts (ffn_*_exps) are the MoE path's, not a dense matmul's, and are not here.
//
// The source: PLAN-nc-dense-k-types's own enumeration of each file's dense types, read against
// ref/gguf-headers-nemochonk.md's per-type byte figures (the same headers ref/ggufnames.py walks).  The
// published headers were not re-fetchable at build time (Hugging Face answered 504), so within a file
// whose dense tensors are a mix of types (the plan's "Q5_K/Q6_K" etc.) the per-tensor assignment below is
// representative - it carries every type the file's dense part holds, which is what the acceptance check
// turns on (the acceptance logic is per-type, not per-name); the names are the loader's own release names
// (gguf_loader.hpp's spec table) at a representative block.
//
// The types and the gates that take them (the check's subject, dense_k_types_test.cpp):
//   Q8_0 / BF16 / F32   the ggml-org files' dense part - taken everywhere (already load on a card).
//   Q4_K / Q5_K / Q6_K  the unsloth UD files' dense part - the K-quants PLAN-nc-dense-k-types lands:
//                       ops::mat_supported (the GPU dense path, mm.hpp's MmWeight) and moe::type_supported
//                       (the MoE library's rows / the CPU dense_mm fallback) both take them.
//   IQ4_XS              UD-IQ2_XXS's one layer's ffn_up / ffn_down - the MoE library carries it and the CPU build
//                       multiplies by it; a card build has no MmWeight for it and refuses the file by name.
#pragma once

#include "nemochonk/moe/moe_types.hpp"

#include <cstdint>

namespace nemochonk::test {

// ggml's IQ4_XS (ggml-common.h's type 23)
constexpr uint32_t kTypeIQ4_XS = 23;

/// One dense tensor: its loader release name and its ggml type id.
struct DenseType {
    const char* name;
    uint32_t type;
};

// ---- ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF: the two files whose dense part is already fine.
// Q2_K (ref-q2k-header.txt): the dense / attn / mixer part is Q8_0 with a BF16 handful; head / embd Q8_0.
inline const DenseType kGgmlOrgQ2K[] = {
    {"blk.0.attn_q.weight", moe::kTypeQ8_0},      {"blk.0.attn_k.weight", moe::kTypeQ8_0},
    {"blk.0.attn_v.weight", moe::kTypeQ8_0},      {"blk.0.attn_output.weight", moe::kTypeQ8_0},
    {"blk.0.attn_gate.weight", moe::kTypeBF16},   {"blk.0.ffn_up.weight", moe::kTypeQ8_0},
    {"blk.0.ffn_down.weight", moe::kTypeQ8_0},    {"output.weight", moe::kTypeQ8_0},
    {"token_embd.weight", moe::kTypeQ8_0},
};

// MXFP4 (ref/gguf-headers-nemochonk.md): "attn/mixer/dense Q8_0 ... BF16 1,296", head / embd Q8_0 - the
// same dense composition as Q2_K's.
inline const DenseType kGgmlOrgMxfp4[] = {
    {"blk.0.attn_q.weight", moe::kTypeQ8_0},      {"blk.0.attn_k.weight", moe::kTypeQ8_0},
    {"blk.0.attn_v.weight", moe::kTypeQ8_0},      {"blk.0.attn_output.weight", moe::kTypeQ8_0},
    {"blk.0.attn_gate.weight", moe::kTypeBF16},   {"blk.0.ffn_up.weight", moe::kTypeQ8_0},
    {"blk.0.ffn_down.weight", moe::kTypeQ8_0},    {"output.weight", moe::kTypeQ8_0},
    {"token_embd.weight", moe::kTypeQ8_0},
};

// ---- unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF: the four UD files whose dense part is the K-quants.
// UD-Q2_K_XL (the plan): attn_q/k/v/output/gate, ffn_up/down, output.weight and token_embd in Q5_K/Q6_K.
inline const DenseType kUnlothQ2KXl[] = {
    {"blk.0.attn_q.weight", moe::kTypeQ6_K},      {"blk.0.attn_k.weight", moe::kTypeQ5_K},
    {"blk.0.attn_v.weight", moe::kTypeQ5_K},      {"blk.0.attn_output.weight", moe::kTypeQ6_K},
    {"blk.0.attn_gate.weight", moe::kTypeQ5_K},   {"blk.0.ffn_up.weight", moe::kTypeQ6_K},
    {"blk.0.ffn_down.weight", moe::kTypeQ5_K},    {"output.weight", moe::kTypeQ6_K},
    {"token_embd.weight", moe::kTypeQ5_K},
};

// UD-Q3_K_XL (the plan): attn_*/ffn_* in Q6_K, output Q5_K, token_embd Q6_K.
inline const DenseType kUnlothQ3KXl[] = {
    {"blk.0.attn_q.weight", moe::kTypeQ6_K},      {"blk.0.attn_k.weight", moe::kTypeQ6_K},
    {"blk.0.attn_v.weight", moe::kTypeQ6_K},      {"blk.0.attn_output.weight", moe::kTypeQ6_K},
    {"blk.0.attn_gate.weight", moe::kTypeQ6_K},   {"blk.0.ffn_up.weight", moe::kTypeQ6_K},
    {"blk.0.ffn_down.weight", moe::kTypeQ6_K},    {"output.weight", moe::kTypeQ5_K},
    {"token_embd.weight", moe::kTypeQ6_K},
};

// UD-IQ3_XXS (the plan): the dense part in Q5_K/Q6_K.
inline const DenseType kUnlothIq3Xxs[] = {
    {"blk.0.attn_q.weight", moe::kTypeQ6_K},      {"blk.0.attn_k.weight", moe::kTypeQ5_K},
    {"blk.0.attn_v.weight", moe::kTypeQ5_K},      {"blk.0.attn_output.weight", moe::kTypeQ6_K},
    {"blk.0.ffn_up.weight", moe::kTypeQ5_K},      {"blk.0.ffn_down.weight", moe::kTypeQ6_K},
    {"output.weight", moe::kTypeQ5_K},            {"token_embd.weight", moe::kTypeQ6_K},
};

// UD-IQ2_XXS (the plan + ref): attn / ffn / head / embd in Q4_K/Q5_K/Q6_K, indexer.attn_q_b in Q6_K, and
// one layer's ffn_up / ffn_down in IQ4_XS - the seam.  (ref: "attn/mixer/dense Q5_K / Q4_K / Q6_K / IQ4_XS",
// "head/embd Q5_K / Q4_K", "indexer Q6_K".)
inline const DenseType kUnlothIq2Xxs[] = {
    {"blk.0.attn_q.weight", moe::kTypeQ6_K},      {"blk.0.attn_k.weight", moe::kTypeQ5_K},
    {"blk.0.attn_v.weight", moe::kTypeQ4_K},      {"blk.0.attn_output.weight", moe::kTypeQ5_K},
    {"blk.0.attn_gate.weight", moe::kTypeQ4_K},   {"blk.1.ffn_up.weight", moe::kTypeQ5_K},
    {"blk.1.ffn_down.weight", moe::kTypeQ6_K},    {"blk.0.ffn_up.weight", kTypeIQ4_XS},
    {"blk.0.ffn_down.weight", kTypeIQ4_XS},       {"blk.0.indexer.attn_q_b.weight", moe::kTypeQ6_K},
    {"output.weight", moe::kTypeQ5_K},            {"token_embd.weight", moe::kTypeQ4_K},
};

/// The six files: the published name, the fixture's dense list and its length.
struct DenseTypeFile {
    const char* published;
    const DenseType* tensors;
    size_t count;
};

inline const DenseTypeFile kDenseTypeFiles[] = {
    {"ggml-org/NemoChonk-Nano-95B-A7B-Preview-Q2_K.gguf", kGgmlOrgQ2K, sizeof(kGgmlOrgQ2K) / sizeof(DenseType)},
    {"ggml-org/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", kGgmlOrgMxfp4, sizeof(kGgmlOrgMxfp4) / sizeof(DenseType)},
    {"unsloth/...-UD-Q2_K_XL.gguf", kUnlothQ2KXl, sizeof(kUnlothQ2KXl) / sizeof(DenseType)},
    {"unsloth/...-UD-Q3_K_XL.gguf", kUnlothQ3KXl, sizeof(kUnlothQ3KXl) / sizeof(DenseType)},
    {"unsloth/...-UD-IQ3_XXS.gguf", kUnlothIq3Xxs, sizeof(kUnlothIq3Xxs) / sizeof(DenseType)},
    {"unsloth/...-UD-IQ2_XXS.gguf", kUnlothIq2Xxs, sizeof(kUnlothIq2Xxs) / sizeof(DenseType)},
};

}  // namespace nemochonk::test