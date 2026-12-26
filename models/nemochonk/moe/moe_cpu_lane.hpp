// models/nemochonk/moe/moe_cpu_lane.hpp - NemoChonk (Mistral 5 Nano) MoE, job N0.8: the CPU lane - the
// RAM-resident experts' rows on the x86 tiers (AVX1 / AVX2 / AVX-512, plus the scalar reference), one
// body per tier (moe/moe_lane_kern.inc, DS4's ds4_mx_kern.inc pattern): the MXFP4 experts' exact int32
// 32-block dots are bit-identical across tiers (DS4's rule) - exact integers (|D| <= 48768), every width
// the same numbers, and the f32 epilogue and block-order accumulation are one shared baseline function
// (moe_cpu_lane.cpp's finish), outside any tier.  The Q8_K-activation types take QFN's vector rows (see
// below), whose integer sums are exact but whose float order is the kernel's.  The numbers are the CPU
// core's (moe.hpp): the activations are
// act_quant's (the golden's q8_0_act / quantize_row_q8_K rules - the lane quantises nothing itself),
// each row's dot the core's qrow_dot op for op (MXFP4: the per-32 exact int dot times
// (act_scale * weight_scale) in f32, summed in f32 in block order; the Q8_K-activation types (Q2_K, IQ3_S,
// and since N1.3 the UD packs' Q4_K / Q5_K / Q6_K and IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ1_S): the scalar
// row is ggml's generic rows through wblock256 / kquant_row_dot, and vector rows (nc-lane-vector-142) take
// QFN's kernels on the tiers that have them - the shared AVX1 include (include/saguaro/kernels/cpu/
// iq_avx1_kern.inc) and engines/qfn's iq_avx2.cpp / iq_avx512.cpp / kq_avx2.cpp / kq_avx1.cpp, compiled into
// this library (moe_cpu_lane.cpp packs the lane's ac / ad into their block_q8_K activations once per call).
// The integer sums are exact on every tier; the float accumulation order is the vector kernel's (ggml's
// AVX / AVX2 / AVX-512 order, not the generic row's), so a vector row is bit for bit where its kernel
// keeps ggml's order and within the test's bound elsewhere - the scalar row stays the fallback, the
// comparison, and the only row for Q3_K and for a tier without a kernel for the type.
// NEMOCHONK_LANE_VECTOR is off by default (unset / 0: the scalar row); =1 enables the vector rows
// (read once, one log line when on, until the KL check on a card has passed - see moe_cpu_lane.cpp).
// The up's relu^2 tanh clamp is the core's relu2_one,
// applied after the raw dot on every tier.  A baseline build
// (no FMA target, as this project's x86 baseline) gives the core's bits exactly; an FMA-compiled
// consumer of moe.hpp may contract its accumulate one ulp a block (the bars absorb that).  The tier is
// picked at first use by CPUID, deterministically (no measurement, no SAGUARO_* knob - CFG-2); the
// scalar tier always runs.  No GPU.
#pragma once

#include "nemochonk/moe/moe_types.hpp"

#include <cstddef>
#include <cstdint>

namespace nemochonk::moe::lane {

// the tiers: scalar always; the x86 ones run where the CPU and the OS take them (tier_ok)
enum Tier { kScalar = 0, kAvx1, kAvx2, kAvx512, kTiers };
constexpr int kMaxN = 8;   // activations a call takes (DS4's rows_n cap)

bool tier_ok(int t);
const char* tier_name(int t);
int tier();   // the default: the highest tier this CPU runs (deterministic order avx512 > avx2 > avx1)
// the Q8_K vector tier rows_tier() will actually run for (requested, wt, contraction): the highest
// tier <= requested whose QFN ISA set this CPU has and which has a kernel for the type, else kScalar
// (Q3_K, NEMOCHONK_LANE_VECTOR unset / 0, a type/tier without a kernel, kq128's in > 8192 fall-through).
// The MXFP4 tiers use tier_ok() instead; tests gate the q8k_close relaxation on this, not on
// tier() != kScalar, so a scalar fall-through stays bit-for-bit.
int vector_tier_for(int requested, uint32_t wt, size_t in);

// y[i][r - r0] for rows [r0, r1) (0 <= r0 <= r1 <= out) and activations i < nt (1 <= nt <= kMaxN).  wt
// one of the lane's expert types (MXFP4 / Q2_K / IQ3_S; the core's own types - F32 / F16 / BF16 / Q8_0 -
// are refused, as the device refuses F32 / BF16 experts), wrow the expert's rows (row_bytes(wt, in)
// apart), ac[i] / ad[i] the core's act_quant(wt, x_i)'s codes and scales (act_blocks(wt, in) scales).
// up applies the relu^2 tanh clamp (clamp), down does not.  in a multiple of 32 (256 for Q2_K / IQ3_S,
// as moe_forward guards).  Throws std::runtime_error on a bad geometry or type; a tier the CPU does not
// run falls back to the scalar one (the bits are the same either way).
void up_tier(int t, uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const int8_t* const* ac,
             const float* const* ad, int nt, float* const* y, float clamp, int r0, int r1);
void down_tier(int t, uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const int8_t* const* ac,
               const float* const* ad, int nt, float* const* y, int r0, int r1);
// the same on the default tier
inline void up(uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const int8_t* const* ac,
               const float* const* ad, int nt, float* const* y, float clamp, int r0, int r1) {
    up_tier(tier(), wt, wrow, in, out, ac, ad, nt, y, clamp, r0, r1);
}
inline void down(uint32_t wt, const uint8_t* wrow, size_t in, size_t out, const int8_t* const* ac,
                 const float* const* ad, int nt, float* const* y, int r0, int r1) {
    down_tier(tier(), wt, wrow, in, out, ac, ad, nt, y, r0, r1);
}

}  // namespace nemochonk::moe::lane