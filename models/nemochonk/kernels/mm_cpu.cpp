// models/nemochonk/kernels/mm_cpu.cpp - the matmul family's CPU backend: the same per-element body as
// mm.cu (mm_body.inc) run as plain host loops.  This is the backend the N0 parity tests run and the
// one a build without CUDA / HIP gets; the API's contracts live in mm.hpp.
#include "nemochonk/kernels/mm.hpp"

#include "mm_body.inc"

#include <cstring>
#include <vector>

namespace nemochonk::kernels {

size_t mm_row_bytes(MmWeight w, size_t in) {
    switch (w) {
    case MmWeight::F32: return in * 4;
    case MmWeight::BF16: return in * 2;
    case MmWeight::Q8_0: return in / 32 * 34;
    case MmWeight::Q4_K: return in / 256 * 144;
    case MmWeight::Q5_K: return in / 256 * 176;
    case MmWeight::Q6_K: return in / 256 * 210;
    }
    return 0;
}

void mm_round_act(const float* x, float* y, size_t rows, size_t in, MmAct act, void* stream) {
    (void) stream;
    const size_t n = rows * in;
    if (act == MmAct::None) {
        if (x != y) std::memcpy(y, x, n * sizeof(float));
        return;
    }
    if (act == MmAct::BF16) {
        for (size_t i = 0; i < n; ++i) y[i] = nc_round_bf16(x[i]);
        return;
    }
    if (act == MmAct::Q8_K) {
        if (in % 256 != 0) return;   // the contract: Q8_K needs whole blocks per row
        for (size_t b = 0; b < n / 256; ++b) nc_q8_K_round_block(x + b * 256, y + b * 256);
        return;
    }
    if (in % 32 != 0) return;   // the contract: Q8_0 needs whole blocks per row
    for (size_t b = 0; b < n / 32; ++b) nc_q8_0_block(x + b * 32, y + b * 32);
}

void mm(const void* W, MmWeight w, const float* x, float* y, size_t rows, size_t out_dim, size_t in_dim,
        void* stream) {
    (void) stream;
    if (rows == 0 || out_dim == 0 || in_dim == 0) return;
    const MmAct act = mm_act_of(w);
    if (act == MmAct::Q8_0 && in_dim % 32 != 0) return;   // the contract: whole blocks per row
    if (act == MmAct::Q8_K && in_dim % 256 != 0) return;  // the contract: whole blocks per row
    const size_t rb = mm_row_bytes(w, in_dim);
    if (act == MmAct::Q8_K) {   // the K-quants: ggml's exact-int path (the Q8_K codes + the generic rows)
        std::vector<int8_t> codes(in_dim);
        std::vector<float> ds(in_dim / 256);
        for (size_t r = 0; r < rows; ++r) {
            const float* xrow = x + r * in_dim;
            float* yrow = y + r * out_dim;
            nc_q8_K_quant_row(xrow, in_dim, codes.data(), ds.data());
            for (size_t o = 0; o < out_dim; ++o)
                yrow[o] = mm_kquant_row_dot(w, (const uint8_t*) W + o * rb, in_dim, codes.data(), ds.data());
        }
        return;
    }
    for (size_t r = 0; r < rows; ++r) {
        const float* xrow = x + r * in_dim;
        float* yrow = y + r * out_dim;
        for (size_t o = 0; o < out_dim; ++o)
            yrow[o] = mm_dot((const char*) W + o * rb, w, xrow, in_dim, act);
    }
}

bool mm_q8_multi(const MmSeg*, int, const float*, size_t, size_t, void*) { return false; }

void ffn_relu2_clamp(float* x, size_t n, float limit, void* stream) {
    (void) stream;
    for (size_t i = 0; i < n; ++i) x[i] = mm_relu2_clamp_f(x[i], limit);
}

void ffn_dense(const void* Wup, MmWeight wup, const void* Wdown, MmWeight wdown, const float* x,
               float* scratch, float* y, size_t rows, size_t E, size_t H, void* stream) {
    mm(Wup, wup, x, scratch, rows, H, E, stream);
    ffn_relu2_clamp(scratch, rows * H, 16.0f, stream);
    mm(Wdown, wdown, scratch, y, rows, E, H, stream);
}

}  // namespace nemochonk::kernels