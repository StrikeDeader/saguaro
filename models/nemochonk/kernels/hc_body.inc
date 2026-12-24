// models/nemochonk/kernels/hc_body.inc - the wide residual's computation in ONE body, shared by the
// CPU backend (hc_cpu.cpp) and the CUDA/HIP kernels (hc.cu): every function here is portable C++,
// and the NC_DEVICE macro (quant_body.inc) makes it a device function under nvcc / hipcc and a plain
// inline under g++.  A stream's op order is therefore the same on every backend; only the loop /
// reduction structure around it is per backend.
//
// Included exactly once per translation unit, after hc.hpp.  Not a header on its own.
//
// The op order mirrors tools/nemochonk/ref.py's forward() read/write (llama.cpp 3ea58b12's
// build_trunk): the read accumulates the streams in f32 in stream order, the RMSNorm's mean is a
// double sum of f32 squares with an f32 mean and scale, the write's mix is an f32 product summed in
// double and rounded to f32 once before the f32 write term is added.

#include "quant_body.inc"

#include <cstddef>

// One channel of the read: s = w[0] * streams[row][0][e], then += w[k] * streams[row][k][e] for
// k >= 1, f32 in stream order (ref.py's read, ggml-cpu's vec_dot_f32 order).  srow points at the
// row's first stream.
NC_DEVICE float hc_read_at(const float* srow, const float* w, size_t S, size_t E, size_t e) {
    float s = w[0] * srow[e];
    for (size_t k = 1; k < S; ++k) s += w[k] * srow[k * E + e];
    return s;
}

// The RMSNorm's per-element parts (ref.py's rms_norm, ggml-cpu's order): the mean is the double
// sum of squares over E rounded to f32, the scale f32(1 / sqrt(mean + eps)), and the output is
// (s * scale) * norm_w in f32.
NC_DEVICE float hc_norm_elem(float s, float inv, float w) { return (s * inv) * w; }

// One (row, output stream s, channel e) of the write: the mix over the input streams (f32 product,
// double sum, f32 once) plus the f32 write term.  streams points at the row's first stream.
NC_DEVICE float hc_write_elem(const float* srow, const float* mix, float w_s, float upd_e, size_t S,
                              size_t E, size_t s, size_t e) {
    double acc = 0.0;
    for (size_t sp = 0; sp < S; ++sp)
        acc += (double) (mix[s * S + sp] * srow[sp * E + e]);
    return (float) acc + w_s * upd_e;
}