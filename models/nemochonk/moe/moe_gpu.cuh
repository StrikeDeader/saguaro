// models/nemochonk/moe/moe_gpu.cuh - N0.7's device path declarations; the kernels live in moe_gpu.cu.
#pragma once

#include "nemochonk/moe/moe_buffers.hpp"
#include "nemochonk/moe/moe_types.hpp"

namespace nemochonk::moe {

// Run one MoE layer on the device: the plan's buffers hold the weights and the two inputs (moe_buffers_upload);
// the launches are gate mm -> router -> latent mm -> the experts' work list -> the grouped experts -> acc +
// rmsnorm -> the shared expert -> latent up + add, and the seams land in the buffers (moe_buffers_download).
// The arithmetic is moe.hpp's CPU core operation for operation - the exact-int path for the quantised types
// (Q8_0 activations for MXFP4 / Q8_0, Q8_K for Q2_K / IQ3_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS,
// ggml-cpu's vec_dot_types), f64 accumulation for F32 / F16 / BF16 - so the device path is the CPU path's bits
// up to FMA contraction and the device tanhf / exp's last-bit differences from the host's libm (the bars
// absorb both; REPORT).
// The experts' types here are MXFP4 / IQ3_S / Q8_0 / Q2_K / IQ2_XXS / IQ2_XS / IQ2_S / IQ1_S / IQ3_XXS and the
// UD-Q4_K_XL file's Q4_K / Q5_K / Q6_K (N1.1; the Q8_K types need their contraction multiple of 256); the
// layer's dense matmuls (gate, latent, shared expert) are F32 / F16 / BF16 / Q8_0 here; F32 / BF16 experts are the CPU core's - no published
// file carries them - and this refuses them.
void moe_gpu_run(const Buffers& B, const Layer& L, size_t T, cudaStream_t s);
// the same run in three parts (N1.3's residency and the shortcut overlap): front = gate mm, router, latent mm and
// the work list (the shortcut read only); experts = the grouped experts whose tables' entries are set (null
// tables = all, from B.up / B.down); back = acc + rmsnorm, the shared expert, latent up + add
// front's gate and router alone
void moe_gpu_route(const Buffers& B, const Layer& L, size_t T, cudaStream_t s);
void moe_gpu_front(const Buffers& B, const Layer& L, size_t T, cudaStream_t s);
// whether a step of T rows takes its picks straight from ids (no grouped work list is made)
bool moe_gpu_direct(const Buffers& B, const Layer& L, size_t T);
void moe_gpu_experts(const Buffers& B, const Layer& L, size_t T, cudaStream_t s, const uint8_t* const* up_tab,
                     const uint8_t* const* down_tab);
void moe_gpu_back(const Buffers& B, const Layer& L, size_t T, cudaStream_t s);
// the expert types moe_gpu_experts runs (F32 / BF16 experts are the CPU core's: the Model runs them on the lane)
bool moe_gpu_expert_types(uint32_t t_up, uint32_t t_down);
// the activation codes' scratch on the current card (grow-only, per host thread): n_in = the inputs' rows x in
// (the latent, the gate's input), n_items = the picks' rows x the expert width; the bytes, and allocated now
size_t moe_gpu_scratch_bytes(size_t n_in, size_t n_items);
bool moe_gpu_scratch_reserve(size_t n_in, size_t n_items);

}  // namespace nemochonk::moe