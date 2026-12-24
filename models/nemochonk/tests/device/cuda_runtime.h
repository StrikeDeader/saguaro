#pragma once
// models/nemochonk/tests/device/cuda_runtime.h - CUDA's device keywords and the few runtime names the family's
// kernels use, for the targets that compile kernels/dsa.cu, kernels/mqa.cu and kernels/mm.cu as C++ on a
// tree with no nvcc and no hipcc (nemochonk_dsa_device_test, nemochonk_mqa_device_test,
// nemochonk_mm_device_test).  It is not a device emulation: __global__ / __device__ / __shared__ stand for
// nothing, threadIdx / blockIdx / blockDim are globals the test sets, __syncthreads() is a no-op and atomicAdd
// is a plain add - so the test drives the kernels one thread at a time (blockDim 1), which is exactly when a
// per-block __shared__ array and a local one are the same thing.
//
// What it proves: the kernels' C++ - their names, types, arities, the arithmetic their bodies call from
// (kernels/dsa.hpp, kernels/mm_body.inc), and their logic on real data against the CPU core.  What it does not
// prove: anything about nvcc's or hipcc's own pass, the launch configuration, the warp behaviour or the
// memory hierarchy.  Those are the card box's.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
};
extern dim3 threadIdx, blockIdx, blockDim, gridDim;

#define __global__
#define __device__
#define __host__
#define __shared__
#define __launch_bounds__(...)
#define __forceinline__ inline
// a memory clobber: the block's shared arrays are written before they are read, and without this
// the compiler cannot see past the no-op and warns about them
#define __syncthreads() __asm__ volatile("" ::: "memory")
#define __syncwarp(...) ((void) 0)
#define __dp4a(a, b, c) (::nemochonk_dsa_stub::dp4a((a), (b), (c)))
#define atomicAdd(p, v) (*(p) += (v))
// the warp shuffle mm.cu's Q8_0 rounding runs.  The test drives the kernels one thread at a time, so a
// shuffle never crosses a lane: the lane's own value stands for the whole warp's (a block of one is the
// only shape the stub runs - and the Q8_K kernels the mm device test drives take no shuffle at all,
// their staging one thread a block by design).
#define __shfl_xor_sync(mask, val, off) ((void) (mask), ((void) (off), (val)))

typedef void* cudaStream_t;
typedef int cudaError_t;
inline constexpr cudaError_t cudaSuccess = 0;

namespace nemochonk_dsa_stub {
// the hardware's signed 8-bit dot product: four byte pairs, summed into the accumulator
inline int dp4a(int a, int b, int c) {
    int s = c;
    for (int j = 0; j < 4; ++j)
        s += (int) (std::int8_t) ((unsigned) a >> (8 * j)) * (int) (std::int8_t) ((unsigned) b >> (8 * j));
    return s;
}
}  // namespace nemochonk_dsa_stub