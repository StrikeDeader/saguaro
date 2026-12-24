// models/nemochonk/moe/moe_buffers.hpp - N0.7's device buffer plan: the device copies of one MoE layer's
// weights and the activations / intermediates the kernels read and write.  Only the CUDA runtime's names are
// used here - no kernel - so the file compiles against the real runtime and against gpu::fake's compat shim
// (the fake backend test exercises the whole plan and the copies off card).
#pragma once

#include "nemochonk/moe/moe_types.hpp"

#include <cuda_runtime.h>

#include <vector>

namespace nemochonk::moe {

// every buffer's size in bytes for one layer at T rows (the launcher's kernels read exactly this layout)
struct Plan {
    uint32_t n_rows = 0, n_experts = 0, n_picks = 0, n_dim = 0, n_latent = 0, n_ffn = 0;   // the geometry
    size_t w_gate = 0, w_lat_down = 0, w_lat_up = 0, w_sh_up = 0, w_sh_down = 0, w_up = 0, w_down = 0;
    size_t bias = 0, routed_norm = 0;
    size_t x = 0, routed_in = 0;
    size_t logits = 0, probs = 0, sel = 0;
    size_t ids = 0, weights = 0;
    size_t latent = 0, acc = 0, routed = 0;
    size_t a = 0, slots = 0;
    size_t shared_inter = 0, shared = 0, y = 0;
    size_t counts = 0, offsets = 0, items_t = 0, items_j = 0;   // the experts' work list
    size_t total = 0;
};
Plan moe_plan(const Layer& L, size_t T);

struct Buffers {
    uint8_t *gate = nullptr, *lat_down = nullptr, *lat_up = nullptr, *sh_up = nullptr, *sh_down = nullptr,
        *up = nullptr, *down = nullptr;
    float *bias = nullptr, *routed_norm = nullptr;
    float *x = nullptr, *routed_in = nullptr;
    float *logits = nullptr, *probs = nullptr, *sel = nullptr;
    int32_t *ids = nullptr;
    float *weights = nullptr;
    float *latent = nullptr, *acc = nullptr, *routed = nullptr;
    float *a = nullptr, *slots = nullptr;
    float *shared_inter = nullptr, *shared = nullptr, *y = nullptr;
    int32_t *counts = nullptr, *offsets = nullptr, *items_t = nullptr, *items_j = nullptr;
};

void moe_buffers_alloc(Buffers& B, const Plan& P, cudaStream_t s);
void moe_buffers_free(Buffers& B, cudaStream_t s);
// the weights (raw GGUF rows), the two 1-D vectors and the two inputs, host -> device
void moe_buffers_upload(Buffers& B, const Layer& L, const float* x, const float* routed, const Plan& P,
                        cudaStream_t s);
// the seams device -> host (a / slots stay on the device: the card checks read them there if they must)
void moe_buffers_download(Buffers& B, MoeResult& R, size_t T, const Plan& P, cudaStream_t s);

}  // namespace nemochonk::moe