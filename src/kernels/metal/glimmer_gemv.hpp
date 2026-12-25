// src/kernels/metal/glimmer_gemv.hpp - gemv / gemv_q's launch with the head's output layout and epilogue.
#pragma once

#include <cstdint>

namespace maya::kernels::metal {

/// y[r * y_row + o] = epilogue(w[o] . x[r]): `q` says x is q8_1 (else f32); scale 1 and cap 0 leave the dot as it is.
void gemv_rows(bool q, int type, const void* w, const void* x, float* y, int64_t n_in, int64_t n_out, int64_t rows, int64_t y_row,
               float scale, float cap, void* stream);

}  // namespace maya::kernels::metal
