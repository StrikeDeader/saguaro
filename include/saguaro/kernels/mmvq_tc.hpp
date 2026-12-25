// include/saguaro/kernels/mmvq_tc.hpp - K-quant weight rows times 2..64 activation rows on int8 tensor cores
// (mma m8n8k16, compute capability 7.5+), for a drafted verify window and the prompt reads.
//
// One warp takes a tile of 16 weight rows and reads each GGUF block once for every column, so the weights'
// bandwidth stays the limit up to 8 rows, and 16 take about 1.25 times as long; past 16 a second form takes 32 or 64 a launch.  The weights are used as they lie in the pack: no repack, no
// extra VRAM beyond the activation copy below.  The terms are native_mmvq's (the exact int32 code products, the
// 6-bit scales, d8 * the code sum for the mins); only the order of the float sums differs, so the outputs agree
// to float rounding.  Every call only enqueues launches on the caller's stream: capturable.
//
// Compute capability 6.1 .. 7.2 has the same entries on INT8 dot products (src/kernels/cuda/mmvq_tc_dp4a.cuh).
#pragma once

#include <cstddef>

namespace maya::kernels {

/// Rows (activation columns) one call takes.
inline constexpr int kMmvqTcMaxRows = 64;

/// True when this build and the current device run the kernel for this shape (Q4_K / Q5_K, 16-byte aligned blocks).
bool mmvq_tc_supported(int ggml_type, const void* weights, int n_in, int ncols);
/// The bytes of the activation copy: columns in groups of 8 (zero-padded), in mma fragment order.
std::size_t mmvq_tc_act_bytes(int n_in, int ncols);
/// Writes that copy from plain q8_1 blocks (quantize_q8_1's layout); one copy serves every matrix reading them.
void mmvq_tc_prepare(const void* x_q8_1, void* x_tc, int n_in, int ncols, void* stream);
/// y[c * n_out + r] = row r of the weights times column c.
void mmvq_tc(int ggml_type, const void* weights, const void* x_tc, float* y, int n_in, int n_out, int ncols,
             void* stream);
/// The prompt reads' form: any number of rows, 64 columns a block (columns past ncols are computed as zeros, so a
/// multiple of 64 wastes nothing).  Its activation copy is its own (mmq_tc_act_bytes / _prepare).
bool mmq_tc_supported(int ggml_type, const void* weights, int n_in);
std::size_t mmq_tc_act_bytes(int n_in, int ncols);
void mmq_tc_prepare(const void* x_q8_1, void* x_tc, int n_in, int ncols, void* stream);
void mmq_tc(int ggml_type, const void* weights, const void* x_tc, float* y, int n_in, int n_out, int ncols,
            void* stream);
/// Benchmarks: (dot products: the first figure is a tile shape, 1 ..) warps sharing a tile's K (1, 2, 4, 8) and groups of 8 columns a launch (1, 2); 0 = the measured choice.
void mmvq_tc_tune(int ksplit, int groups);

}  // namespace maya::kernels
