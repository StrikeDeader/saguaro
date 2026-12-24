// models/glimmer/kernels/glm_tp_sum.inc - the group all-reduce's sum in ONE body, shared by the CPU
// backend (glm_tp_cpu.cpp) and the CUDA / HIP kernels (glm_tp.cu): every function here is portable C++,
// and GL_DEVICE makes it host + device under nvcc / hipcc and a plain inline under g++ (the
// linear_body.inc pattern).  An element's op order is therefore the same on every backend; only the
// launch shape around it is per backend.  Included exactly once per translation unit, after glm_tp.hpp.
// Not a header on its own.
//
// The reduction order is FIXED in member order (ik2's --tp invariant: the same bits on every member, so
// the replicated parts - the stream, the norms - stay identical).  The F32 body is ik2's tp_sum4_kernel
// order; the F16 body is DS4's host-mapped all-reduce's arithmetic bit for bit (src/ds4/ds4_host_ar.cpp's
// ar_host_sum, itself ar_rs16_kernel's): each partial to F32 exactly (f32_from_f16 is exact), the adds
// in member order, the clamp with a NaN to -65504 (the fmaxf-then-fminf shape), then round-to-nearest-
// even to FP16 (f16_from_f32's rtne, the numpy-oracle-verified converter).  Both are our tree's code
// (D-043: nothing lifted from llama.cpp, so no MIT notice; #28777 is read as the caution it is - the
// K/V heads are replicated whole, never shared-cut).

#include "saguaro/kernels/f16_bits.hpp"

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define GL_DEVICE __host__ __device__ __forceinline__
#else
#define GL_DEVICE static inline
#endif

namespace glimmer::kernels {
namespace detail {

GL_DEVICE float tp_sum_f32_body(const float* const* parts, int64_t nm, int64_t i) {
    float a = parts[0][i];
    for (int64_t j = 1; j < nm; ++j) a += parts[j][i];
    return a;
}

GL_DEVICE uint16_t tp_sum_f16_body(const uint16_t* const* parts, int64_t nm, int64_t i) {
    float v = maya::kernels::f32_from_f16(parts[0][i]);
    for (int64_t j = 1; j < nm; ++j) v += maya::kernels::f32_from_f16(parts[j][i]);
    v = v != v ? -65504.0f : v < -65504.0f ? -65504.0f : v > 65504.0f ? 65504.0f : v;
    return maya::kernels::f16_from_f32(v);
}

}  // namespace detail
}  // namespace glimmer::kernels