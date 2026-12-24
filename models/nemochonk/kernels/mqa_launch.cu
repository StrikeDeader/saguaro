// models/nemochonk/kernels/mqa_launch.cu - the NemoChonk MQA library's launchers (PLAN-nemochonk N0.6): the
// one place in the family that spells CUDA's / HIP's launch syntax, so kernels/mqa.cu - the kernels themselves -
// stays ordinary C++ that a tree with no toolkit can compile and run (tests/device).  mqa_device.hpp declares
// both halves, so a signature that drifts is a compile error, not a silent one.
#include "nemochonk/kernels/mqa_device.hpp"

#include <cuda_runtime.h>

namespace nemochonk::mqa {

void mqa_gather_device(const std::int8_t* code, long long code_stride, const float* scale, long long scale_stride,
                       const int* picks, long long picks_stride, const int* np, int tile, int dim, int np_max,
                       float* gathered, cudaStream_t s) {
    if (tile <= 0 || dim <= 0) return;
    mqa_gather_kernel<<<tile, (unsigned) mqa_shape().block, 0, s>>>(code, code_stride, scale, scale_stride, picks,
                                                                    picks_stride, np, dim, np_max, gathered);
}

void mqa_attn_device(const float* q, const float* gathered, const int* np, int tile, int heads, int dim, float scale,
                     int splits, int np_max, double* partials, double* scratch, cudaStream_t s) {
    if (tile <= 0 || heads <= 0 || dim <= 0 || splits < 1) return;
    const dim3 grid((unsigned) tile, (unsigned) heads, (unsigned) splits);
    mqa_attn_kernel<<<grid, (unsigned) mqa_shape().block, 0, s>>>(q, gathered, np, heads, dim, scale, splits,
                                                                  np_max, partials, scratch);
}

void mqa_merge_device(const double* partials, int tile, int splits, int heads, int dim, float* out,
                      cudaStream_t s) {
    if (tile <= 0 || heads <= 0 || dim <= 0 || splits < 1) return;
    const dim3 grid((unsigned) tile, (unsigned) heads, 1);
    mqa_merge_kernel<<<grid, (unsigned) mqa_shape().block, 0, s>>>(partials, splits, heads, dim, out);
}

}  // namespace nemochonk::mqa
