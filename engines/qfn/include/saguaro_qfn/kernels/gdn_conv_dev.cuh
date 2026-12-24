// include/saguaro_qfn/kernels/gdn_conv_dev.cuh - the decode GDN's causal-conv step and its SiLU, ONE copy each.
//
// qe5 (idea 6 of the QEngine survey, SURVEY.md): the causal conv that used to be its own launch
// (`gdn.cu`'s `gdn_conv_kernel`, followed by a DtoD copy and `elementwise.cu`'s `silu_kernel`) moves into
// the qkv in-projection's epilogue (`gdn_conv_fuse.cu`).  For the fused and unfused pipelines to agree
// BITWISE the epilogue must compute EXACTLY the expressions the standalone kernels computed - same
// operations, same precision, same order - so both live here once and the parity tests check the fused
// pipeline against the standalone sequence bitwise (the standalone kernels are untouched and remain the
// reference, exactly as `s_rowdev.cuh` is for the GEMV rows).
//
// Unlike `s_rowdev.cuh` and `swiglu.cuh` this header is HOST-portable too (the `STRATA_GDN_CONV_HD`
// macro, as `bf16_bits.hpp` does): the CPU unit test `gdn_conv_fuse_test.cpp` runs these very expressions
// against transcriptions of the two standalone kernels, so the drift this header exists to prevent is
// caught without a GPU.
#pragma once

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_GDN_CONV_HD __host__ __device__
#else
#define STRATA_GDN_CONV_HD
#endif

namespace strata::kernels {

/// `gdn_conv_kernel`'s body (`gdn.cu`), verbatim: the d_conv-tap dot with the carried history prepended
/// (`state[0]` is the OLDEST input, the new one lands in the LAST tap), then the slide - drop the oldest,
/// append the newest.  Returns the PRE-SiLU conv value; `state` is this channel's d_conv-1 history and is
/// updated in place.  Layout: `state` is channel-major (`state + c*(d_conv-1)`), `w` is GGML-native
/// (`w + c*d_conv + i` is tap i of channel c) - the same two the standalone kernel indexes.
STRATA_GDN_CONV_HD inline float gdn_conv_tap(float* state, int d_conv, float x, const float* w) {
    float acc = 0.0f;
    for (int i = 0; i < d_conv - 1; ++i) acc += state[i] * w[i];   // kernel[0] reads the OLDEST state row
    acc += x * w[d_conv - 1];                                      // the new input lands in the LAST tap
    for (int i = 0; i < d_conv - 2; ++i) state[i] = state[i + 1];  // slide: drop the oldest, append the newest
    state[d_conv - 2] = x;
    return acc;
}

/// `silu_kernel`'s expression (`elementwise.cu`), verbatim: DOUBLE then cast - the reference's `np.exp` on
/// an f32 array is computed to f32 precision by a different algorithm than `expf`, and the reference is the
/// oracle.  This is the LEGACY decode path's silu; the native path's `__expf` variants are different
/// kernels with different contracts and do not come through here.
STRATA_GDN_CONV_HD inline float silu_f32(float x) {
    const double v = (double) x;
    return (float) (v / (1.0 + exp(-v)));
}

}  // namespace strata::kernels