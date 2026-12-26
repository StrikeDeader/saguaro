// models/nemochonk/moe/moe_pick.hpp - a few rows of a step against quantised matrices, every ggml type: the experts a step
// picked (a block a pick, its matrix found through the pointer table) or one dense matrix.  The kernels sit with the
// read's (moe_pick.cu, llama.cpp's vector products); a build without them leaves the hooks null.
#pragma once

#include <cstddef>
#include <cstdint>

namespace nemochonk::moe {

struct PickArgs {
    const uint8_t* w = nullptr;          // the matrix, or expert 0's
    const uint8_t* const* tab = nullptr; // [expert] -> its matrix (null: not on this card)
    const int32_t* ids = nullptr;        // [item] -> expert; null: every item multiplies `w`
    size_t w_row = 0, w_e = 0;           // bytes a row, an expert
    const void* xq = nullptr;            // the rounded activations: pick_bytes() of them
    int per_x = 1;                       // items that share an activation row
    int in = 0, out = 0;
    float* y = nullptr;                  // (items, out)
    const float* add = nullptr;          // epi 2
    float clamp = 0.0f;                  // epi 1: the clamped squared relu
};
constexpr size_t pick_bytes(size_t values) { return values / 32 * 36; }

struct PickHooks {
    bool (*type)(uint32_t t, int in) = nullptr;
    void (*quant)(const float* x, void* xq, size_t values, void* stream) = nullptr;
    void (*run)(uint32_t t, int epi, const PickArgs& a, int items, void* stream) = nullptr;
};
inline PickHooks& pick_hooks() {
    static PickHooks h;
    return h;
}
// off (cards where these kernels were not measured): only MXFP4 / Q8_0 experts go pick by pick, up to 64 of them
inline bool& pick_wide() {
    static bool on = true;
    return on;
}
namespace rd {
void install_picks();   // (before the first step; moe_pick.cu)
}
}  // namespace nemochonk::moe
