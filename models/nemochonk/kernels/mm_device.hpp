// models/nemochonk/kernels/mm_device.hpp - the matmul family's device kernels (kernels/mm.cu): CUDA and
// HIP from one source.  Only a build with a backend on includes this; the CPU build links
// kernels/mm_cpu.cpp alone.  The kernels are declared here so kernels/mm_launch.cu - the one file that
// spells the launch syntax - and the family's off-card device test (tests/device, which compiles mm.cu
// as C++ against tests/device/cuda_runtime.h) call the same definitions; a signature that drifts is a
// compile error, not a silent one.
#pragma once

#include <cuda_runtime.h>

#include "nemochonk/kernels/mm.hpp"

namespace nemochonk::kernels {

// The kernels themselves (kernels/mm.cu defines them; kernels/mm_launch.cu is their only caller in a
// device build).  The arithmetic is mm_body.inc's - the one body both backends run.
__global__ void mm_round_el_kernel(const float* x, float* y, size_t n, int bf16);
__global__ void mm_round_q8_kernel(const float* x, float* y, size_t nblocks);
__global__ void mm_round_q8k_kernel(const float* x, float* y, size_t nblocks);
__global__ void mm_kernel(const char* W, int wtype, const float* x, float* y, int64_t n, int64_t out_dim,
                          int64_t in_dim, int64_t rb, int act);
// The K-quants' two shapes (PLAN-nc-dense-kquant-gpu): the decode GEMV (rows == 1, outputs strided
// over the whole grid) and the prefill GEMM (one block a row), both staging the Q8_K activations
// into the shared buffer the launchers size: in_dim codes + in_dim / 256 f32 scales.
__global__ void mm_kquant_gemv_kernel(const char* W, int wtype, int64_t rb, const float* x, float* y,
                                      int64_t out_dim, int64_t in_dim);
__global__ void mm_kquant_gemm_kernel(const char* W, int wtype, int64_t rb, const float* x, float* y,
                                      int64_t out_dim, int64_t in_dim);
__global__ void ffn_relu2_clamp_kernel(float* x, size_t n, float limit);

}  // namespace nemochonk::kernels