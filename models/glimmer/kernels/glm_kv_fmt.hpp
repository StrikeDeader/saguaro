// models/glimmer/kernels/glm_kv_fmt.hpp - the trained global K/V format (GL0.3a; DESIGN-glimmer-shared.md
// keeps it family-local until a second model trains it): Meta's fractional_q4, per token and K/V head,
// INT4 per 32 along head_dim, K quantised after the QK-norm and V after v_proj (qat_quantization_spec.json,
// meta-models/Muse-Glimmer-1.5-30B-INT4 rev a40eef960bfb, Apache-2.0 - the job's listed input; the file is
// fetched under scratch/, never committed, and the formula is quoted here):
//
//   span   = where(high - low > 0, high - low, abs(high))
//   scale  = fp16(max(span / 15.0, 2^-24))
//   offset = fp16(low / scale)
//   q      = rtne(x / scale - offset).clamp(0, 15)
//   dequant = (q + offset) * scale
//
// low/high are the group's f32 min/max; the scale and the offset ("the FP16 fractional offset" - a
// zero-point that is not a multiple of the scale) round to FP16 round-to-nearest-even, the tree's
// f16_bits.hpp converter (the numpy-oracle-verified one); x / scale and the dequant evaluate in f32.
// rtne is std::nearbyintf / nearbyintf - round-to-nearest, ties-to-even in the default mode, which is
// what the spec's "rtne" names.  The formula's domain: the FP16 scale caps a group's span at 15 x 65504
// (above it the spec's scale overflows); the trained model's post-QK-norm K and post-v_proj V stay
// orders of magnitude below that - the QAT ran with this formula.
//
// The record (per token, K/V head and side, head_dim a multiple of 32): the plan's byte figure is
// "64 B codes + 16 B scale/offset each" at head_dim 128 - the codes first, group-major (group g's 32
// codes in bytes 16g..16g+15, code i of the group in byte 16g + i/2's LOW nibble for even i and the HIGH
// nibble for odd i), then the 4 (FP16 scale, FP16 offset) pairs, 4 B a group.  head_dim/2 + head_dim/8
// bytes a record: 80 B at 128 (x 2 sides x 2 heads x 13 layers = the plan's 4,160 B/token), 40 B at 64.
//
// MAYA_HD throughout: the family's append kernel (device) and the CPU reference share these bodies, so
// a record's bits are the same on every backend.
#pragma once

#include "saguaro/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>

namespace glimmer::kernels {

/// The INT4-g32 record's format id: the shared kernels' enum (maya::kernels::GlmKvFmt) carries F32 /
/// FP16 / INT8-g32 as 0 / 1 / 2; the trained format extends it at 3 and only the family's kernels read it.
inline constexpr int kGlmKvInt4G32 = 3;

/// The bytes one INT4-g32 record takes at head_dim (the plan's 80 B at 128).
MAYA_HD inline int64_t glm_int4_record_bytes(int64_t head_dim) { return head_dim / 2 + head_dim / 8; }

/// The groups per record (head_dim / 32) and the bytes one group's codes take (16).
MAYA_HD inline int64_t glm_int4_groups(int64_t head_dim) { return head_dim / 32; }

/// The record's group g metadata (scale, offset FP16 bits): the 4 B that follow the codes.
MAYA_HD inline uint16_t* glm_int4_meta(uint8_t* rec, int64_t head_dim, int64_t g) {
    return (uint16_t*) (rec + head_dim / 2 + 4 * g);
}

/// One group's quantisation, Meta's formula verbatim: low/high the group's min/max, the span rule, the
/// FP16 scale and offset, the rtne code clamped to [0, 15].  `codes` is the group's 16 bytes (32 codes,
/// low nibble first); `meta` receives the group's (scale, offset) bits.  MAYA_HD.
MAYA_HD inline void glm_int4_quant_group(const float* x, uint8_t* codes, uint16_t* meta) {
    float low = x[0], high = x[0];
    for (int i = 1; i < 32; ++i) {
        low = fminf(low, x[i]);
        high = fmaxf(high, x[i]);
    }
    const float span = (high - low > 0.0f) ? (high - low) : fabsf(high);
    float s = span / 15.0f;
    if (s < 5.9604644775390625e-08f) s = 5.9604644775390625e-08f;   // 2^-24, exactly
    const uint16_t sb = maya::kernels::f16_from_f32(s);
    const float scale = maya::kernels::f32_from_f16(sb);
    const uint16_t ob = maya::kernels::f16_from_f32(low / scale);
    const float offset = maya::kernels::f32_from_f16(ob);
    meta[0] = sb;
    meta[1] = ob;
    for (int i = 0; i < 32; i += 2) {
        float q0 = nearbyintf(x[i] / scale - offset);
        float q1 = nearbyintf(x[i + 1] / scale - offset);
        q0 = q0 < 0.0f ? 0.0f : (q0 > 15.0f ? 15.0f : q0);
        q1 = q1 < 0.0f ? 0.0f : (q1 > 15.0f ? 15.0f : q1);
        codes[i / 2] = (uint8_t) ((uint32_t) q0 | ((uint32_t) q1 << 4));
    }
}

/// One group's dequantisation: (q + offset) * scale, f32, the codes' low nibble first.  MAYA_HD.
MAYA_HD inline void glm_int4_dequant_group(const uint8_t* codes, const uint16_t* meta, float* out) {
    const float scale = maya::kernels::f32_from_f16(meta[0]);
    const float offset = maya::kernels::f32_from_f16(meta[1]);
    for (int i = 0; i < 32; ++i) {
        const uint32_t q = (codes[i / 2] >> (4 * (i % 2))) & 0xFu;
        out[i] = ((float) q + offset) * scale;
    }
}

/// The record's value at dimension d (d in [0, head_dim)): the group's codes then its metadata.
/// MAYA_HD - the INT4 loader of glimmer_decode_body.cuh's templated decode kernels.
MAYA_HD inline float glm_int4_g32_load(const void* rec, int64_t head_dim, int64_t d) {
    const uint8_t* r = (const uint8_t*) rec;
    const int64_t g = d / 32, i = d % 32;
    const uint32_t q = (r[g * 16 + i / 2] >> (4 * (i % 2))) & 0xFu;
    const uint16_t* meta = (const uint16_t*) (r + head_dim / 2 + 4 * g);
    return ((float) q + maya::kernels::f32_from_f16(meta[1])) * maya::kernels::f32_from_f16(meta[0]);
}

/// The INT8-g32 record's FP16 scale bits - the bits form of maya::kernels::glm_int8_scale_from_amax
/// (the shared header exposes the value; the record stores the bits and glm_kv_load reads them back).
/// MAYA_HD: the family's append (both backends) writes the same bits.
MAYA_HD inline uint16_t glm_int8_scale_bits(float amax) {
    float s = amax / 127.0f;
    if (s < 5.9604644775390625e-08f) s = 5.9604644775390625e-08f;   // 2^-24, exactly
    return maya::kernels::f16_from_f32(s);
}

}  // namespace glimmer::kernels