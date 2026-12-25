// models/glimmer/kernels/glm_rdna4.cuh - what the family's gfx12 (RDNA 4, wave32) attention bodies share: the FP16 matrix
// product and the K/V record's load, eight values a lane.  A lane of the A operand holds row l % 16, values 8 (l / 16) ..
// + 7; of B column l % 16, the same half; of the result rows 8 (l / 16) .. + 7 of column l % 16.
#pragma once

#include "saguaro/kernels/rdna_wmma.hpp"

#include <cstdint>

#if defined(__HIPCC__) && defined(__GFX12__)
namespace glimmer::kernels {
using h8v = _Float16 __attribute__((ext_vector_type(8)));
using maya::kernels::wmma_f8;

__device__ __forceinline__ wmma_f8 mma_f16(h8v a, h8v b, wmma_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
// Eight values of a record from d8 on, as FP16
template <bool Int4, int Hd = 128>
__device__ __forceinline__ h8v eight(const char* r, int d8) {
    if constexpr (!Int4) return *(const h8v*) (r + 2 * d8);
    const uint32_t c = *(const uint32_t*) (r + d8 / 2), meta = *(const uint32_t*) (r + Hd / 2 + 4 * (d8 / 32));
    const float sc = (float) __builtin_bit_cast(_Float16, (unsigned short) meta);
    const float off = (float) __builtin_bit_cast(_Float16, (unsigned short) (meta >> 16));
    h8v h;
#pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = (_Float16) (((float) ((c >> (4 * j)) & 15u) + off) * sc);
    return h;
}
}  // namespace glimmer::kernels
#endif
