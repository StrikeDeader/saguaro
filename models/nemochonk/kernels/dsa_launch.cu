// models/nemochonk/kernels/dsa_launch.cu - the NemoChonk DSA library's launchers (PLAN-nemochonk N0.5): the
// one place in the family that spells CUDA's / HIP's launch syntax, so kernels/dsa.cu - the kernels themselves -
// stays ordinary C++ that a tree with no toolkit can compile and run (tests/device).  dsa_device.hpp declares
// both halves, so a signature that drifts is a compile error, not a silent one.
#include "nemochonk/kernels/dsa_device.hpp"

#include <cuda_runtime.h>

namespace nemochonk::dsa {

namespace {
// a block a row, f32 block sums (dsa.cu's one-thread-a-row kernel took ~350 us a decode call)
__device__ float block_sum(float v, float* part) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) part[32] = v;
    }
    __syncthreads();
    const float r = part[32];
    __syncthreads();
    return r;
}
__global__ void layer_norm_rows_kernel(const float* x, const float* w, const float* b, int n, float eps, float* y) {
    __shared__ float part[33];
    const float* xr = x + (size_t) blockIdx.x * n;
    float* yr = y + (size_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, part) / (float) n;
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v += (xr[i] - mean) * (xr[i] - mean);
    const float inv = 1.0f / sqrtf(block_sum(v, part) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}
// the k norm and the key store in one launch: the norm above into shared memory, then quant_key over it
__global__ void layer_norm_key_store_kernel(const float* x, const float* w, const float* b, int n, float eps,
                                            std::int8_t* code, float* scale) {
    extern __shared__ float xn[];
    __shared__ float part[33];
    const float* xr = x + (size_t) blockIdx.x * n;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s, part) / (float) n;
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) v += (xr[i] - mean) * (xr[i] - mean);
    const float inv = 1.0f / sqrtf(block_sum(v, part) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) xn[i] = (xr[i] - mean) * inv * w[i] + b[i];
    __syncthreads();
    if (threadIdx.x == 0) quant_key(xn, n, code + (size_t) blockIdx.x * n, scale + blockIdx.x);
}
}  // namespace

void layer_norm_device(const float* x, const float* w, const float* b, int n, float eps, int rows, float* y,
                       cudaStream_t s) {
    if (rows <= 0 || n <= 0) return;
    layer_norm_rows_kernel<<<rows, n >= 1024 ? 256 : 128, 0, s>>>(x, w, b, n, eps, y);
}

void layer_norm_key_store_device(const float* x, const float* w, const float* b, int n, float eps, int rows,
                                 std::int8_t* code, float* scale, cudaStream_t s) {
    if (rows <= 0 || n <= 0) return;
    layer_norm_key_store_kernel<<<rows, n >= 1024 ? 256 : 128, (size_t) n * 4, s>>>(x, w, b, n, eps, code, scale);
}

void index_scores_f32_device(const float* iq, const float* ik, const float* iw, int n0, int T, int n, int heads,
                             int dim, float* out, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    index_score_f32_kernel<<<T, 256, 0, s>>>(iq, ik, iw, n0, T, n, heads, dim, out);
}

void index_scores_i8_device(const float* iq, const float* iw, const std::int8_t* kcode, const float* kscale, int n0,
                            int T, int n, int heads, int dim, float* out, cudaStream_t s) {
    if (T <= 0 || n <= 0) return;
    const size_t shm = (size_t) heads * dim + (size_t) (heads * dim / kActBlock) * sizeof(float);
    index_score_i8_kernel<<<T, 256, shm, s>>>(iq, iw, kcode, kscale, n0, T, n, heads, dim, out);
}

void topk_device(const float* score, long long stride, int n0, int T, int topk, int* out, float* margin,
                 cudaStream_t s) {
    if (T <= 0 || topk <= 0) return;
    topk_kernel<<<T, kTopkBlock, 0, s>>>(score, stride, n0, T, topk, out, margin);
}

}  // namespace nemochonk::dsa
