// src/ling/ling_mv_heads.hpp - the head offsets iq::mv_heads hands each of its jobs, kept out of the .cu so a CPU test
// can hold the adapter to them (tests/ling_mv_heads_test.cpp; the adapter itself, src/ling/ling_ds4_compat.cu, is the
// only other reader, and no CUDA header is involved in either).
//
// The units are the kernel's own pointer arithmetic, member by member - mv_heads_kernel does
// b.w += blockIdx.y * w_st; b.xq += blockIdx.y * xq_st; b.xd += blockIdx.y * xd_st; b.y += blockIdx.y * y_st
// (v1.1.84:src/ds4/ds4_iq.cu:1551-1554, this tree's copy of that kernel src/hy4/ds4/ds4_iq.cu:1357-1360), so each
// stride counts what its member points at: w_stride and xq_stride in **bytes** (a uint8_t row, an int8_t row),
// xd_stride and y_stride in **float elements** (the F32 scales, the F32 output).  The calls the engine makes pass them
// that way (src/ling/ling_model.cu:2127 / :2142 the k_b / v_b decode, :4108 / :4130 the window pair, with y_stride the
// head's KL or v_head output floats), as does src/hy4/hy4_model.cu:5556 where the same jobs are built by hand against
// mv_heads at :5543 - so head h's output starts where head h - 1's ends, and the heads fill y back to back.
// (Round 1's review of this port found the adapter moving y in bytes instead: every head after the first then wrote on
// top of the previous heads' k_b / v_b, which is what the test named above is the check for.)
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::ds4::gguf::iq {

/// The head h's four pointers, b's advanced by h strides in the units above (h >= 0).
struct MvHeadPtrs {
    const uint8_t* w;
    const int8_t* xq;
    const float* xd;
    float* y;
};

inline MvHeadPtrs mv_head_ptrs(const uint8_t* w, const int8_t* xq, const float* xd, float* y, int h, size_t w_stride,
                               size_t xq_stride, size_t xd_stride, size_t y_stride) {
    return {w + (size_t) h * w_stride, xq + (size_t) h * xq_stride, xd + (size_t) h * xd_stride,
            y + (size_t) h * y_stride};
}

}  // namespace maya::ds4::gguf::iq
