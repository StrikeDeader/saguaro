// src/mm3/mm3_kv_fmt.hpp - the K / V caches' row formats and their bytes, without a GPU header: the kernels
// (mm3_kernels.cuh) and the model host's declaration (models/mm3) count a row by the same functions.
#pragma once

#include <cstddef>
#include <string>

#ifdef __host__   // (cuda_runtime.h / the HIP compat header came first: the kernels call these too)
#define MM3_FMT_HD __host__ __device__
#else
#define MM3_FMT_HD
#endif

// MiniMax-M3.1's swigluoai alpha, the one value the EXL3 kernels are written for (Geo::read checks a pack's against it)
namespace maya::mm3::exl3 {
constexpr float kSwigluAlpha = 1.702f;
}

namespace mm3::k {

/// The K / V caches' row formats - a row is one position's one KV head, 128 values: its codes, then (another array)
/// its scales.
///   kKvBf16  256 bytes of BF16 values (the model's dtype: exact)
///   kKvI8    128 int8 round(v / s), an F32 scale s = max |v| / 127
///   kKvFp8   128 E4M3 codes, a UE8M0 power-of-two scale a group of 32 (the scale byte: its F32 exponent)
///   kKvFp4   64 bytes of E2M1 codes (value 2i in the low nibble), an E4M3 scale a group of 16 (NVFP4's)
constexpr int kKvBf16 = 0, kKvI8 = 1, kKvFp8 = 2, kKvFp4 = 3;
MM3_FMT_HD constexpr size_t kv_code_bytes(int f) { return f == kKvBf16 ? 256 : f == kKvFp4 ? 64 : 128; }
MM3_FMT_HD constexpr size_t kv_scale_bytes(int f) { return f == kKvBf16 ? 0 : f == kKvFp4 ? 8 : 4; }
/// A row's bytes in all (codes and scales)
MM3_FMT_HD constexpr size_t kv_row_bytes(int f) { return kv_code_bytes(f) + kv_scale_bytes(f); }
/// The bytes of a layer's K and V caches of `rows` rows (positions x KV heads) in formats kf / vf.
inline size_t kv_bytes(int kf, int vf, size_t rows) { return rows * (kv_row_bytes(kf) + kv_row_bytes(vf)); }

/// A format's name (bf16, int8, fp8, fp4) and back (-1: none of them).
inline const char* kv_name(int f) { return f == kKvI8 ? "int8" : f == kKvFp8 ? "fp8" : f == kKvFp4 ? "fp4" : "bf16"; }
inline int kv_parse(const char* s) {
    const std::string v = s;
    return v == "bf16" || v == "16" ? kKvBf16 : v == "int8" || v == "i8" ? kKvI8 : v == "fp8" || v == "8" ? kKvFp8
           : v == "fp4" || v == "4" ? kKvFp4 : -1;
}

}  // namespace mm3::k
