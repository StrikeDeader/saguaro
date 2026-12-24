// models/nemochonk/kernels/quant_body.inc - the family's bit-exact conversions and the Q8_0
// activation rounding, shared by the mm and hc bodies.  Bit-exact with ref/fixture.hpp (verified
// against ggml at N0.1) and tools/nemochonk/gguf.py; the library stands alone, so they live here
// once and both bodies include this (the guard makes a double include harmless).
//
// Included exactly once per translation unit.  Not a header on its own.

#ifndef NEMOCHONK_QUANT_BODY_INC
#define NEMOCHONK_QUANT_BODY_INC

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define NC_DEVICE __device__ __forceinline__
#else
#define NC_DEVICE static inline
#endif

NC_DEVICE float nc_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

NC_DEVICE uint16_t nc_f32_to_bf16(float f) {   // ggml_compute_fp32_to_bf16: nearest even, NaN kept quiet
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffff) > 0x7f800000) return (uint16_t) ((u >> 16) | 64);
    return (uint16_t) ((u + (0x7fff + ((u >> 16) & 1))) >> 16);
}

NC_DEVICE float nc_round_bf16(float f) { return nc_bf16_to_f32(nc_f32_to_bf16(f)); }

NC_DEVICE float nc_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t) (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; --e; }
            u = s | (e << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000 | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

NC_DEVICE uint16_t nc_f32_to_f16(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000;
    int32_t e = (int32_t) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffff;
    if (((u >> 23) & 0xff) == 0xff) return (uint16_t) (s | 0x7c00 | (m ? 0x200 : 0));
    if (e >= 31) return (uint16_t) (s | 0x7c00);
    if (e <= 0) {
        if (e < -10) return (uint16_t) s;
        m |= 0x800000;
        uint32_t sh = (uint32_t) (14 - e), hm = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return (uint16_t) (s | hm);
    }
    uint32_t hm = m >> 13, rem = m & 0x1fff;
    uint32_t out = s | ((uint32_t) e << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) ++out;
    return (uint16_t) out;
}

// One Q8_0 block of 32 activations, ggml-cpu's SIMD quantizer as it runs on x86 AVX / ARM NEON
// (id = 127/amax, ties to even; an f16 scale of 0 zeroes the block), dequantised back - the
// activation a Q8_0 / MXFP4 matmul sees on ggml's CPU path (the NC BAR's gguf.q8_0_act).
NC_DEVICE void nc_q8_0_block(const float* x, float* y) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(x[j]));
    const float dh = nc_f16_to_f32(nc_f32_to_f16(amax / 127.0f));
    const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
    for (int j = 0; j < 32; ++j) y[j] = dh != 0.0f ? std::nearbyint(x[j] * id) * dh : 0.0f;
}

#endif  // NEMOCHONK_QUANT_BODY_INC