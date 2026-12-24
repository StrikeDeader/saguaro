// models/nemochonk/kernels/hc.cu - the wide residual, ONE source for CUDA (nvcc) and HIP (hipcc):
// plain FP32/FP64 math and wave32-safe shuffles through the hip_compat layer, no WMMA and no
// arch-specific feature - the same per-element body as the CPU backend (hc_body.inc).  The read is
// one warp per row (the RMSNorm's double sum by a shuffle tree, as gdp.cu's l2 kernel); the write
// one thread per (row, stream, channel).  The activation rounding is mm_round_act's (mm.cu), run
// over the read's output - the fused read+norm+quant of hc.hpp, one launch per step.
//
// Pointer space: device pointers (the API copies nothing itself; the host-side tests that run under
// a GPU build need a device-memory harness first - REPORT's card checks).
#include "nemochonk/kernels/hc.hpp"

#include "hc_body.inc"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace nemochonk::kernels {
namespace {

constexpr int kReadThreads = 512;   // a block a row (a decode step has one row: a lone warp sat ~180 us on it)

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

/// One warp per row: the read's f32 stream sum, the double sum of squares by a shuffle tree, then
/// the f32 mean / scale / weight (hc_body.inc's order).  The activation rounding is a later launch.
__global__ void hc_read_norm_kernel(const float* streams, const float* w, const float* norm_w, float* out,
                                    int64_t S, int64_t E, float eps) {
    const int64_t row = blockIdx.x;
    const float* srow = streams + row * S * E;
    float* orow = out + row * E;
    float acc = 0.0f;   // f32 sums (the G2 KL bar, not bit parity, is NemoChonk's gate)
    for (int64_t e = threadIdx.x; e < E; e += blockDim.x) {
        const float s = hc_read_at(srow, w, (size_t) S, (size_t) E, (size_t) e);
        acc += s * s;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float part[32];
    __shared__ float ssum;
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (threadIdx.x == 0) ssum = v;
    }
    __syncthreads();
    const float mean = ssum / (float) E;
    const float inv = 1.0f / sqrtf(mean + eps);
    for (int64_t e = threadIdx.x; e < E; e += blockDim.x) {
        const float s = hc_read_at(srow, w, (size_t) S, (size_t) E, (size_t) e);
        orow[e] = hc_norm_elem(s, inv, norm_w[e]);
    }
}

/// One thread per (row, output stream, channel): the write's mix + update term.
__global__ void hc_write_kernel(const float* streams, const float* mix, const float* w, const float* upd,
                                float* out, int64_t n, int64_t S, int64_t E) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    const int64_t e = gid % E, s = (gid / E) % S, row = gid / (S * E);
    out[gid] = hc_write_elem(streams + row * S * E, mix, w[s], upd[row * E + e], (size_t) S, (size_t) E,
                             (size_t) s, (size_t) e);
}

}  // namespace

void hc_read_norm(const float* streams, const float* w, const float* norm_w, float* out, size_t rows,
                  size_t S, size_t E, double eps, MmAct act, void* stream) {
    if (rows == 0 || S == 0 || E == 0) return;
    if (act == MmAct::Q8_0 && E % 32 != 0) return;   // the contract: whole blocks per row
    hc_read_norm_kernel<<<(unsigned) rows, kReadThreads, 0, (cudaStream_t) stream>>>(
        streams, w, norm_w, out, (int64_t) S, (int64_t) E, (float) eps);
    check("hc_read_norm");
    if (act != MmAct::None) mm_round_act(out, out, rows, E, act, stream);
    sync("hc_read_norm", stream);
}

void hc_write(const float* streams, const float* mix, const float* w, const float* upd, float* out,
              size_t rows, size_t S, size_t E, void* stream) {
    if (rows == 0 || S == 0 || E == 0) return;
    const int64_t n = (int64_t) rows * (int64_t) S * (int64_t) E;
    hc_write_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        streams, mix, w, upd, out, n, (int64_t) S, (int64_t) E);
    check("hc_write");
    sync("hc_write", stream);
}

}  // namespace nemochonk::kernels