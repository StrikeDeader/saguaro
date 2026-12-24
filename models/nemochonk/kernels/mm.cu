// models/nemochonk/kernels/mm.cu - the matmul family's kernels, ONE source for CUDA (nvcc) and HIP
// (hipcc): plain FP32/FP64 math and wave32-safe shuffles through the hip_compat layer, no WMMA and no
// arch-specific feature - the same per-element body as the CPU backend (mm_body.inc), one thread per
// output element, the Q8_0 activation rounding one warp per 32-block.  The K-quants
// (PLAN-nc-dense-kquant-gpu) stage the Q8_K activations with one thread per 256-block (serial,
// shuffle-free - the off-card test drives them one thread at a time) into shared memory, then run
// the row's eight-lane dot grid-strided over outputs: the decode GEMV (rows == 1) and the prefill
// GEMM (one block a row).  The launch shapes are the correctness-first ones (N0): every thread reads
// its W row and the activation row straight from global (the activation row is small and shared by
// the row's outputs, so the loads hit cache); tensor-core tiles, dp4a and the amax hoist are the
// tuning passes (N0.11 and the family's N1).
//
// The kernels and nothing else: kernels/mm_launch.cu is the one file that spells the launch syntax
// (the dsa / mqa split) and carries the host-side scratch (the Q8_0 codes and the pre-rounded
// activations) and the kernels only the launchers call - the tiled F32 / BF16 form and the Q8_0
// weights' int paths (PLAN-nc-speed-mmvq) - the dsa_launch.cu shape (a __global__ template the
// launcher instantiates and a #pragma-unroll'd kernel stay in the one translation unit that
// launches them, and this file stays the ordinary C++ a tree with no toolkit can compile and run:
// tests/device drives the kernels here one thread at a time).  mm_device.hpp declares them, so a
// signature that drifts is a compile error, not a silent one.
//
// Pointer space: device pointers (the API copies nothing itself; the host-side tests that run under
// a GPU build need a device-memory harness first - REPORT's card checks).
#include "nemochonk/kernels/mm_device.hpp"

#include "mm_body.inc"

namespace nemochonk::kernels {

__global__ void mm_round_el_kernel(const float* x, float* y, size_t n, int bf16) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) blockDim.x * gridDim.x;
    for (; i < n; i += stride) y[i] = bf16 ? nc_round_bf16(x[i]) : x[i];
}

/// One warp per 32-element block: the amax by a shuffle tree (the same value on every lane), then
/// the SIMD rounding (id = 127/amax, ties to even) - nc_q8_0_block's order, one block per warp.
__global__ void mm_round_q8_kernel(const float* x, float* y, size_t nblocks) {
    const size_t b = (size_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (b >= nblocks) return;
    const float v = x[b * 32 + lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float dh = nc_f16_to_f32(nc_f32_to_f16(amax / 127.0f));
    const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
    y[b * 32 + lane] = dh != 0.0f ? std::nearbyint(v * id) * dh : 0.0f;
}

/// One thread per 256-block, grid-strided (a one-block, one-thread run covers every block - the
/// off-card test's shape): the block's Q8_K round trip (nc_q8_K_round_block).
__global__ void mm_round_q8k_kernel(const float* x, float* y, size_t nblocks) {
    for (size_t b = (size_t) blockIdx.x * blockDim.x + threadIdx.x; b < nblocks;
         b += (size_t) blockDim.x * gridDim.x)
        nc_q8_K_round_block(x + b * 256, y + b * 256);
}

/// One thread per (row, output): the dot with the activation rounding fused (mm_act_at), the W row
/// read at its stored width.
__global__ void mm_kernel(const char* W, int wtype, const float* x, float* y, int64_t n, int64_t out_dim,
                          int64_t in_dim, int64_t rb, int act) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    const int64_t r = gid / out_dim, o = gid % out_dim;
    y[gid] = mm_dot(W + o * rb, (MmWeight) wtype, x + r * in_dim, (size_t) in_dim, (MmAct) act);
}

/// The K-quants' decode GEMV (rows == 1): the one activation row staged into shared memory with one
/// thread per 256-block (nc_q8_K_block's serial order, no shuffle - the off-card test's shape), then
/// the outputs grid-strided over the whole grid, the row's eight-lane dot (mm_kquant_row_dot) per
/// output.  The shared staging buffer the launchers size: in_dim codes + in_dim / 256 f32 scales.
__global__ void mm_kquant_gemv_kernel(const char* W, int wtype, int64_t rb, const float* x, float* y,
                                      int64_t out_dim, int64_t in_dim) {
    extern __shared__ unsigned char smem[];
    int8_t* codes = (int8_t*) smem;
    float* ds = (float*) (smem + in_dim);
    const int64_t nb = in_dim / 256;
    for (int64_t b = threadIdx.x; b < nb; b += blockDim.x) nc_q8_K_block(x + b * 256, codes + b * 256, ds + b);
    __syncthreads();
    for (int64_t o = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; o < out_dim;
         o += (int64_t) blockDim.x * gridDim.x)
        y[o] = mm_kquant_row_dot((MmWeight) wtype, (const uint8_t*) W + o * rb, (size_t) in_dim, codes, ds);
}

/// The K-quants' prefill GEMM (rows > 1): one block a row, the row's activations staged the same
/// way, the row's outputs strided over the block's threads.
__global__ void mm_kquant_gemm_kernel(const char* W, int wtype, int64_t rb, const float* x, float* y,
                                      int64_t out_dim, int64_t in_dim) {
    extern __shared__ unsigned char smem[];
    int8_t* codes = (int8_t*) smem;
    float* ds = (float*) (smem + in_dim);
    const float* xrow = x + (int64_t) blockIdx.x * in_dim;
    float* yrow = y + (int64_t) blockIdx.x * out_dim;
    const int64_t nb = in_dim / 256;
    for (int64_t b = threadIdx.x; b < nb; b += blockDim.x) nc_q8_K_block(xrow + b * 256, codes + b * 256, ds + b);
    __syncthreads();
    for (int64_t o = threadIdx.x; o < out_dim; o += blockDim.x)
        yrow[o] = mm_kquant_row_dot((MmWeight) wtype, (const uint8_t*) W + o * rb, (size_t) in_dim, codes, ds);
}

__global__ void ffn_relu2_clamp_kernel(float* x, size_t n, float limit) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) blockDim.x * gridDim.x;
    for (; i < n; i += stride) x[i] = mm_relu2_clamp_f(x[i], limit);
}

}  // namespace nemochonk::kernels