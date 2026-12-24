// include/saguaro/kernels/q8_1_finite.hpp - the finite half range for the K/V writers (basalt PR 1999's idea, as
// engines/qfn's saguaro_qfn/kernels/q8_1_finite.hpp carries it for the QFN engine).
//
// A value large enough makes an INT8 group's stored scale (amax / 127) overflow to inf past ~8.3M - 127x fp16's
// range - and a value past fp16's range but below that keeps a finite scale yet dequantizes to inf in the fp16
// gather, poisoning attention the same way: every read of the group then forms 0 * inf = NaN, the NaN reaches
// attention, the residual stream and the head, and the poisoned block is saved with the conversation. Held to the
// largest finite half, such a group gives an approximate value instead of NaN. Every value inside fp16's range is
// stored bit for bit as before: q8_1_finite and the scale clamp are no-ops there, and the code cap is exactly 127
// whenever the stored scale is at most 515.8 (65504 / 127). A NaN stays NaN through q8_1_finite (the comparison is
// false for it), and an all-NaN group's amax is NaN, which takes q8_group_quant's `amax > 0.0f` false branch:
// scale 0, codes 0 - a lost group that reads back as 0.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "saguaro/kernels/f16_bits.hpp"

namespace maya::kernels {

constexpr float kHalfMax = 65504.0f;

__device__ __forceinline__ float q8_1_finite(const float v) {
    return fabsf(v) > kHalfMax ? copysignf(kHalfMax, v) : v;
}

/// The INT8 KV group's quantization arithmetic, shared by every writer that stores an fp16 scale (the GLM latent
/// records' lat8_store_warp / lat_put and kv_q8.cu's append): the scale is held to the finite half range, and the
/// code cap keeps every dequantized value a reader forms inside it. __fdiv_rn pins the two divisions, so the bits
/// are the same in a fast-math translation unit.
struct q8_group {
    uint16_t sbits;   // the group's scale as fp16 bits
    float sf;         // the stored scale as f32: quantize against it
    int qcap;         // the largest code whose dequantized value stays finite
};

__device__ __forceinline__ q8_group q8_group_quant(const float amax) {
    const uint16_t sbits = amax > 0.0f ? f16_from_f32(fminf(__fdiv_rn(amax, 127.0f), kHalfMax)) : 0;
    const float sf = f32_from_f16(sbits);
    const int qcap = sf > 0.0f ? (int) fminf(127.0f, floorf(__fdiv_rn(kHalfMax, sf))) : 0;
    return {sbits, sf, qcap};
}

}  // namespace maya::kernels