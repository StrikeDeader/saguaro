// models/nemochonk/mtp/mtp.cu - the MTP head's device kernels, ONE source for CUDA (nvcc) and HIP (hipcc):
// plain FP32, wave32-safe (32-thread blocks, __shfl_down_sync through the hip_compat layer on AMD), no WMMA
// and no arch-specific feature.  The kernels are the layer's own (mtp.hpp's device side): the attention over
// the picked rows, the rms norms and the entries' fused norms + concat (PLAN-nc-fuse-141 item 2, the norm's
// own row body per half).  Both run mtp.hpp's inline core - mtp_attn_head for the attention,
// the warp reduction for the norms - so a row's op order is the CPU backend's (mtp.cpp) up to the norm's
// reduction order, which is per backend the way gdp.cu's is and the family's bars absorb.
//
// The launch shapes are the correctness-first ones (N0): the attention kernel runs one thread per (row, head)
// pair - the softmax over the picks is a two-pass scan in the thread, no cross-thread reduction to get wrong -
// and staging the picks or tuning the block shapes is N0.11's gfx1201 pass.  The projections, the indexer and
// the MoE reach the device through their own libraries' kernels (kernels/dsa.cu, moe/moe_gpu.cu) and the
// runtime's GEMV (N0.9); this file does not restate them.
#include "nemochonk/mtp/mtp.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace nemochonk::mtp {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// the null stream orders every launch already; a host sync after each call is a debugging aid (NEMOCHONK_SYNC=1)
void sync(const char* what, void* stream) {
    static const bool dbg = std::getenv("NEMOCHONK_SYNC") != nullptr;
    if (stream == nullptr && dbg) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

/// One thread per (row, head) pair: mtp_attn_head over that head's picks against the state's K / V.  gid
/// encodes (row, head); the row's picks are picks + (gid / heads) * topk.
__global__ void mtp_attn_kernel(const float* q, const float* K, const float* V, const int32_t* picks,
                                int64_t heads, int64_t head_dim, int64_t topk, double sqrt_hd, int64_t total,
                                float* kqv) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    mtp_attn_head(q + gid * head_dim, K, V, picks + (gid / heads) * topk, topk, head_dim, sqrt_hd,
                  kqv + gid * head_dim);
}

/// A row a block: the double sum of squares by shuffle trees, a warp each, then over the warps; then the f32 scale and
/// the weight (the ggml_rms_norm order).
constexpr int kNormThreads = 256;
__device__ __forceinline__ void rms_norm_row(const float* xp, float* yp, const float* w, int64_t n, float eps, double* part) {
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) acc += (double) xp[i] * (double) xp[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (threadIdx.x < 32) part[threadIdx.x] = 0;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = acc;
    __syncthreads();
    double sum = 0;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) sum += part[i];
    const float inv = 1.0f / sqrtf((float) (sum / (double) n) + eps);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) yp[i] = xp[i] * inv * w[i];
}
__global__ void mtp_rms_norm_kernel(const float* x, float* y, const float* w, int64_t n, float eps) {
    __shared__ double part[32];
    const int64_t row = blockIdx.x;
    rms_norm_row(x + row * n, y + row * n, w, n, eps, part);
}
/// The MTP entries' two norms straight into their concat: block y 0 the embedding row's half, 1 the trunk row's.
__global__ void mtp_entry_norms_kernel(const float* emb, const float* hin, const float* ew, const float* hw,
                                       float eps, float* cat, int64_t n) {
    __shared__ double part[32];
    const int64_t row = blockIdx.x;
    const bool e = blockIdx.y == 0;
    rms_norm_row((e ? emb : hin) + row * n, cat + row * 2 * n + (e ? 0 : n), e ? ew : hw, n, eps, part);
}

}  // namespace

void mtp_attn_launch(const float* q, const float* K, const float* V, const int32_t* picks, int64_t T,
                     int64_t heads, int64_t head_dim, int64_t topk, float* kqv, void* stream) {
    if (T <= 0 || heads <= 0 || head_dim <= 0) return;
    const int64_t total = T * heads;
    const double sqrt_hd = std::sqrt((double) head_dim);
    const int blocks = (int) ((total + 255) / 256);
    mtp_attn_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(q, K, V, picks, heads, head_dim, topk, sqrt_hd,
                                                               total, kqv);
    check("mtp_attn_launch");
    sync("mtp_attn_launch", stream);
}

void mtp_rms_norm_launch(const float* x, float* y, const float* w, int64_t rows, int64_t n, float eps,
                         void* stream) {
    if (rows <= 0 || n <= 0) return;
    mtp_rms_norm_kernel<<<(unsigned) rows, kNormThreads, 0, (cudaStream_t) stream>>>(x, y, w, n, eps);
    check("mtp_rms_norm_launch");
    sync("mtp_rms_norm_launch", stream);
}

void mtp_entry_norms_launch(const float* emb, const float* hin, const float* ew, const float* hw, float eps,
                            float* cat, int64_t rows, int64_t n, void* stream) {
    if (rows <= 0 || n <= 0) return;
    mtp_entry_norms_kernel<<<dim3((unsigned) rows, 2), kNormThreads, 0, (cudaStream_t) stream>>>(emb, hin, ew, hw, eps, cat, n);
    check("mtp_entry_norms_launch");
    sync("mtp_entry_norms_launch", stream);
}

}  // namespace nemochonk::mtp