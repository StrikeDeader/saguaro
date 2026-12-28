// models/nemochonk/moe/moe_read.hpp - a prompt read's routed experts as grouped integer matrix products: every
// active expert of a card in one launch a matrix (llama.cpp's MMQ tiles, int8 tensor cores where the card has them),
// the experts' rows found through the residency's pointer tables.
#pragma once

#include <cstddef>
#include <cstdint>

namespace nemochonk::moe::rd {

// this build and the current card have the products for the two expert types (ggml type numbers)
bool supported(uint32_t t_up, uint32_t t_down, int64_t lat, int64_t ffn);

// the scratch run() needs beside the batch's activations; batch: the picks held at once
size_t scratch_bytes(int64_t T, int64_t k, int64_t ne, int64_t lat, int64_t ffn, int64_t batch);

struct Part {   // one card's picks of a read: those its tables hold
    uint32_t t_up = 0, t_down = 0;
    int64_t T = 0, k = 0, ne = 0, lat = 0, ffn = 0;
    float clamp = 0.0f;
    const float* latent = nullptr;    // (T, lat)
    const int32_t* ids = nullptr;     // (T, k)
    const float* weights = nullptr;   // (T, k)
    const uint8_t* const* up_tab = nullptr;
    const uint8_t* const* down_tab = nullptr;
    void* scratch = nullptr;   // scratch_bytes()
    int64_t batch = 0;
    float* a = nullptr;        // (batch, ffn)
    float* y = nullptr;        // (batch, lat)
    float* sum = nullptr;      // (T, lat): the weighted sum of the card's own picks
};
void run(const Part& p, void* stream);

// sum += far (may be null), then y = rms_norm(sum) * w a row
void merge_norm(float* sum, const float* theirs, const float* w, float* y, int64_t T, int64_t lat, float eps, void* stream);

}  // namespace nemochonk::moe::rd
