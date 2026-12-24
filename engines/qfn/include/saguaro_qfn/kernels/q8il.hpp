// include/saguaro_qfn/kernels/q8il.hpp - the Q8_0 batched-row dot, host and device (SAGUARO_SM61_Q8IL).
//
// The Tesla P40 decodes compute-bound: no tensor cores, and a verify window's rows (the decoding chats + MTP draft
// rows) each run their mat-vec against the same Q8_0 weights on their own.  The interleaved multi-row kernels
// (native_mmvq.cu's IL family) load each weight block once and dp4a it against every column; the per-column body is
// the single-column Q8_0 dot's own expression, so every row stays bitwise the per-row kernel's.  That body lives
// here - the device trait in native_mmvq.cu calls it, and src/kernels/q8il_rows_test.cpp pins it bit for bit on the
// CPU (the two walks, the interleaved copy's indexing and this dot), which is the off-card gate for a kernel the
// sandbox's box cannot compile.
//
// The arithmetic is small_q8_dot(Q80Block*, Q81Block*, iqs) verbatim: two __dp4a of the row's two 32-bit int8 words
// against the column's, the integer sum accumulated in that order, then the two fp16 scales widened to float and
// the product taken as `d0 * d1 * float(sumi)`.  Where there is no `__dp4a` to call (the host build, and either HIP
// pass - see the guard below) the byte-wise signed form dp4a computes stands in (1.2.5's dp4a.hpp reference: signed
// bytes, int32 accumulate - exact for every input, and the test's own scalar reference below), and fp16 -> float is
// f16_bits.hpp's f32_from_f16, exact for every fp16 pattern.  Nothing inside the dot can contract: the sum is int32 (no f32 add at all) and the two multiplications
// have no add to fuse with, under -fmad or --use_fast_math alike.  What a CALLER does with the result is not this
// header's claim, and the two differ: the per-row kernel adds in place (`tmp[j][i] += F::apply(...)`,
// native_mmvq.cu:1226 - a mul+add pair nvcc's default -fmad=true may fuse) while the IL kernel adds a materialized
// `float o[NC]` (`acc[v][i][c] += o[c]`, :1737), so whether both fuse identically is the compiler's choice and the
// CPU pin cannot see the card question.  The bitwise claim is gated on the card - mmvq_il_parity's Q8_0 cases and
// the engine's identity gate - not here.
#pragma once

#include <cstdint>

#include "saguaro_qfn/kernels/f16_bits.hpp" // f32_from_f16 (host and device)

// __dp4a in CUDA's device pass (dp4a.hpp: native from sm_61, the exact vmad emulation below it - the CUDA-only
// header native_mmvq.cu already includes before this one); the byte-wise signed form dp4a itself performs
// (dp4a.hpp's fallback reference, and the test's own scalar reference) everywhere else, where a CPU test or another
// pass runs the same body.
//
// CUDA's pass only, on purpose - `__CUDA_ARCH__` alone, NOT f16_bits.hpp's `|| __HIP_DEVICE_COMPILE__`.  A HIP
// device pass that takes the upper branch gets dp4a.hpp's `STRATA_DP4A` = `__dp4a`, and at native_mmvq.cu:28 (this
// include, ahead of the shimmed <cuda_fp16.h>/<cuda_runtime.h> at :39-40) hip_compat has not defined that name
// yet, so the file would not compile; f16_bits' guard pattern does not carry here, because f16_bits names no
// device-only intrinsic.  IL is CUDA-only anyway (native_mmvq.cu's `#else  // HIP: no interleaved path`), so the
// HIP pass only ever compiles this header's other form - marked STRATA_HD so it stays callable from `q8il_dot`'s
// device half and the file builds.
#if defined(__CUDA_ARCH__)
#ifndef STRATA_DP4A
#include "saguaro_qfn/kernels/dp4a.hpp"
#endif
#define STRATA_Q8IL_DP4A(a, b, c) STRATA_DP4A((a), (b), (c))
#else
STRATA_HD inline int strata_q8il_dp4a_ref(int a, int b, int c) {
    const unsigned ua = (unsigned) a, ub = (unsigned) b;
    int r = c;
    for (int i = 0; i < 4; ++i)
        r += (int) (signed char) ((ua >> (8 * i)) & 0xFFu) * (int) (signed char) ((ub >> (8 * i)) & 0xFFu);
    return r;
}
#define STRATA_Q8IL_DP4A(a, b, c) strata_q8il_dp4a_ref((a), (b), (c))
#endif

namespace strata::kernels {

/// One Q8_0 weight pair (w0, w1) against one column's activation pair (u0, u1) and the block scales: small_q8_dot's
/// expression, the same operations in the same order, for the single-column kernel, the multi-column kernel's
/// `apply` and the interleaved multi-row kernels' per-column `out[c]`.  `STRATA_HD` (f16_bits.hpp's macro, from the
/// include above) because both spaces call it: `__device__` from native_mmvq.cu's `IlQ8_0::apply`, host from
/// q8il_rows_test - plain `inline` would make nvcc's device pass see a host function and refuse the call site.
STRATA_HD inline float q8il_dot(int w0, int w1, int u0, int u1, float d0, float d1) {
    int sumi = STRATA_Q8IL_DP4A(w0, u0, 0);
    sumi = STRATA_Q8IL_DP4A(w1, u1, sumi);
    return d0 * d1 * (float) sumi;
}

}  // namespace strata::kernels
