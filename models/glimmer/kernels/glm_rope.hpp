// models/glimmer/kernels/glm_rope.hpp - the family's RoPE (GL0.3a; DESIGN-glimmer-shared.md keeps it
// family-local: the local layers' RoPE is this family's, and the global layers are NoPE - the kernel's
// is_local flag routes around it).  The contract is tools/glimmer/ref.py's rope(), which replicates
// ggml_rope_cache_init's incremental f32 theta (ref/DECISIONS-ken-glimmer.md's transcription):
//
//   ts = fp32(base ** fp32(-2 / head_dim))          // the theta scale, host-side, one value per layer
//   theta = fp32(pos);  per pair i: cos[i] = fp32(cos(f64(theta))), sin[i] = fp32(sin(f64(theta)));
//                              theta = fp32(theta * ts)     // the walk is f32-SEQUENTIAL - never pos*ts^i
//   out[2i] = v0*cos[i] - v1*sin[i];  out[2i+1] = v0*sin[i] + v1*cos[i]   // consecutive pairs, full head_dim
//
// The walk's order is the numerics: theta_i is i sequential f32 multiplies of ts (the golden bar's slack
// does not cover a different association - theta at pos ~ 1M has an ulp of 0.06, and cos of it moves by
// that).  ts is computed ONCE on the host (glm_rope_theta_scale) and passed to the kernels, so the device
// walk multiplies the same bits, and takes the f64 cos / sin rounded once and the products rounded before
// the add (review S2).  The device's f64 cos / sin are not correctly rounded (CUDA: 2 f64 ulp), so a pair's
// f32 cos / sin may land 1 ulp from the host's where the f64 results straddle an f32 midpoint (~2^-28 a
// value); the rotation on them is the host's bit for bit.  glm_rope_bits_test holds both bars (review F1).
//
// ref.py rotates the FULL head_dim (its assert: rope_dim == head_dim); head_dim is a multiple of 32 at
// every geometry this tree carries (64 tiny, 128 real), so a warp's lanes take pairs lane, lane+32, ...
#pragma once

#include "saguaro/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>

namespace glimmer::kernels {

/// The theta scale, ref.py's ts: fp32(base) ** fp32(-2 / head_dim), the exponent the f64 quotient rounded
/// to f32 (np.float32(-2.0 / n)), the power the host's powf - native_rope.cu pins the same host-side
/// float powf before any device fast powf, and the family's goldens hold this value.
inline float glm_rope_theta_scale(float base, int64_t head_dim) {
    return std::pow(base, (float) (-2.0 / (double) head_dim));
}

/// One position's cos / sin table, ref.py's order: theta starts at pos (f32-exact below 2^24), each pair
/// takes (fp32(cos(f64(theta))), fp32(sin(f64(theta)))) and then theta = fp32(theta * ts).  `cos_t` /
/// `sin_t` take head_dim / 2 floats.  Host-only (the device kernel walks inline with the same f64 trig).
inline void glm_rope_table(float* cos_t, float* sin_t, int64_t head_dim, float ts, float pos) {
    float theta = pos;
    for (int64_t i = 0; i < head_dim / 2; ++i) {
        cos_t[i] = (float) std::cos((double) theta);
        sin_t[i] = (float) std::sin((double) theta);
        theta = theta * ts;
    }
}

/// In-place rotation of one position's head_dim values, ref.py's order (consecutive pairs).  `x` is the
/// row's head_dim values; cos_t / sin_t the table above.
MAYA_HD inline void glm_rope_rotate(float* x, const float* cos_t, const float* sin_t, int64_t head_dim) {
    for (int64_t i = 0; i < head_dim / 2; ++i) {
        const float v0 = x[2 * i], v1 = x[2 * i + 1];
        x[2 * i] = v0 * cos_t[i] - v1 * sin_t[i];
        x[2 * i + 1] = v0 * sin_t[i] + v1 * cos_t[i];
    }
}

}  // namespace glimmer::kernels