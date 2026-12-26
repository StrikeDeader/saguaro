// src/ik2/ik2_host.hpp - the Inkling 2 engine as a library: ik2_main.cu's own load and its one-chat step, called by the
// model host's family (models/ik2/ik2_model.cpp) with the conversation's state in the caller's memory. Built from
// ik2_main.cu with SAGUARO_IK2_HOSTED; the engine runs on one thread of its own. One engine a process (its state is
// global) and its VRAM goes with the process.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ik2::host {

struct Config {
    std::string model;     // the GGUF (its first shard)
    int ctx = 0;           // the context (sizes the attention's work buffers)
    int chunk = 2048;      // the most tokens a forward pass reads; the sliding layers' rings hold window + chunk rows
    int tp = 1;            // the members: visible GPUs 0 .. tp - 1
};

// One layer visit's state on its member's GPU. k, v: [cap][KV x D] rows (FP16 or FP8, SAGUARO_IK2_KV); the convs'
// histories [3][KV x D] and [3][C] floats.
struct VisitState {
    void *k = nullptr, *v = nullptr;
    float *h_k = nullptr, *h_v = nullptr, *h_attn = nullptr, *h_mlp = nullptr;
    int cap = 0;           // rows: a full layer's positions, a sliding layer's ring
    bool operator==(const VisitState&) const = default;
};

// Loads the model; false + err. Every expert must fit in VRAM (else err says so).
bool load(const Config& c, std::string& err);

// tokens at pos .. pos + n - 1 of the conversation whose state is st ([member x visits + visit]). pos 0 starts it: the
// convs' histories are zeroed. logits: the last token's [n_vocab] floats, to device memory (dev >= 0), host memory
// (-1), or not wanted (null). stop: looked at between passes. done: the tokens written.
bool forward(const std::vector<VisitState>& st, const int32_t* tokens, int n, int64_t pos, float* logits, int dev,
             const std::atomic<bool>* stop, int64_t& done, std::string& err);

}  // namespace ik2::host
