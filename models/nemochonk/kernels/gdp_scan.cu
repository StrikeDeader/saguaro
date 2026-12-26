// models/nemochonk/kernels/gdp_scan.cu - gdp_step's recurrence over a chunk of tokens, a warp a state column.
//
// Column (row, head, j) of the state depends on no other column, so the scan is serial in the tokens only: a warp
// holds the column's d values in registers (d / 32 a lane), the sums are warp reductions.  The same recurrence as
// gdp_step with the dot products summed in another order (f32 rounding).
#include "nemochonk/kernels/gdp.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include "nemochonk/kernels/gdp_body.inc"

#include <cmath>
#include <stdexcept>
#include <string>

namespace nemochonk::kernels {
namespace {

constexpr int kScanWarps = 8;   // columns a block (they share the head's q / k rows in L1)

struct ScanArgs {
    float* state;
    const float *q, *k, *v, *decay, *beta;
    float* o;
    int h, vd, r, rows, w;
    float iq;   // 1 / sqrt(d)
    float* win;
    int64_t win_slot;
};

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xFFFFFFFFu, x, off);
    return x;
}

// N: the column's values a lane (d = 32 N); lane l holds i = l + 32 n
template <int N>
__global__ void __launch_bounds__(32 * kScanWarps) gdp_scan_kernel(const ScanArgs a) {
    const int lane = threadIdx.x & 31, j = (int) blockIdx.y * kScanWarps + (threadIdx.x >> 5);
    if (j >= a.vd) return;
    const int row = blockIdx.x / a.h, hh = blockIdx.x % a.h, d = 32 * N;
    const int64_t hv = (int64_t) a.h * a.vd, S = hv * d, hd = (int64_t) a.h * d;
    float* col = a.state + row * S + (int64_t) hh * a.vd + j;
    float s[N];
#pragma unroll
    for (int n = 0; n < N; ++n) s[n] = col[(lane + 32 * n) * hv];
    for (int t = 0; t < a.w; ++t) {
        const int64_t tok = (int64_t) t * a.rows + row;
        const float dec = expf(a.decay[tok * a.h + hh]);
#pragma unroll
        for (int n = 0; n < N; ++n) s[n] *= dec;
        for (int u = 0; u < a.r; ++u) {
            const float* kp = a.k + (tok * a.r + u) * hd + (int64_t) hh * d + lane;
            float kv[N], sk = 0.0f;
#pragma unroll
            for (int n = 0; n < N; ++n) kv[n] = kp[32 * n];
#pragma unroll
            for (int n = 0; n < N; ++n) sk += s[n] * kv[n];
            sk = warp_sum(sk);
            const float dlt = (a.v[(tok * a.r + u) * hv + (int64_t) hh * a.vd + j] - sk) *
                              a.beta[(tok * a.r + u) * a.h + hh];
#pragma unroll
            for (int n = 0; n < N; ++n) s[n] += kv[n] * dlt;
        }
        if (a.win) {
            float* ws = a.win + (int64_t) (t + 1) * a.win_slot + (int64_t) hh * a.vd + j;
#pragma unroll
            for (int n = 0; n < N; ++n) ws[(lane + 32 * n) * hv] = s[n];
        }
        const float* qp = a.q + tok * hd + (int64_t) hh * d + lane;
        float dot = 0.0f;
#pragma unroll
        for (int n = 0; n < N; ++n) dot += s[n] * qp[32 * n];
        dot = warp_sum(dot);
        if (lane == 0) a.o[tok * hv + (int64_t) hh * a.vd + j] = dot * a.iq;
    }
#pragma unroll
    for (int n = 0; n < N; ++n) col[(lane + 32 * n) * hv] = s[n];
}

}  // namespace

bool gdp_scan(float* state, const float* q, const float* k, const float* v, const float* decay, const float* beta,
              float* o, const GdpShapes& s, int64_t rows, int64_t w, float* win, int64_t win_slot, void* stream) {
    if (rows <= 0 || w <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0) return false;
    if (win != nullptr && (rows != 1 || win_slot <= 0)) return false;
    const ScanArgs a{state, q, k, v, decay, beta, o, (int) s.h, (int) s.v, (int) s.r, (int) rows, (int) w,
                     (float) (1.0 / std::sqrt((double) s.d)), win, win_slot};
    const dim3 g((unsigned) (rows * s.h), (unsigned) ((s.v + kScanWarps - 1) / kScanWarps));
    const cudaStream_t cs = (cudaStream_t) stream;
    if (s.d == 128) gdp_scan_kernel<4><<<g, 32 * kScanWarps, 0, cs>>>(a);
    else if (s.d == 64) gdp_scan_kernel<2><<<g, 32 * kScanWarps, 0, cs>>>(a);
    else if (s.d == 32) gdp_scan_kernel<1><<<g, 32 * kScanWarps, 0, cs>>>(a);
    else return false;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("gdp_scan: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace nemochonk::kernels
