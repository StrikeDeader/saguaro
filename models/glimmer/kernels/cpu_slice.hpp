// models/glimmer/kernels/cpu_slice.hpp - GL0.8: the dense CPU slice for 16 GB cards (Q8).
//
// A 16 GB card holds Muse Glimmer 1.5 30B's Q4_K weights (13.89 GiB) with ~1.5 GiB left for K/V, so one
// conversation fits but the card alone is the whole model's decode.  The CPU slice gives the host a role
// in the FFN: a planner-set share of each layer's FFN is computed on the CPU beside the card's share and
// the two are joined at the down projection's reduction point.  The CPU is a member of the TP group (the
// runtime's `exec` member kind "cpu"); this library is the CPU member's compute, with no runtime
// dependency (GL0's rule) - the runtime calls it and sums the partials.
//
// The FFN is SwiGLU, n_embd -> n_ff -> n_embd (30B: 6656 -> 19968; tiny: 128 -> 256):
//
//     x --[gate, up]--> silu(gate) * up = act --[down]--> y
//
// The share is [j0, j1) of the n_ff dimension: the gate/up projections' rows j0..j1 and the down
// projection's matching n_ff slice.  The CPU and the card each compute their share's partial down
// projection over their own slice of act; the runtime sums them (y = y_card + y_cpu).  Splitting the
// gate/up's output columns and the down's reduction axis together is what makes the join exact: every
// act value a down row reads is produced by exactly one member.
//
// WEIGHT TYPES are the stable ggml ids linear.hpp takes (Q4_K 12 and the UD types the loader accepts,
// plus the element types); a weight tensor reaches the CPU slice unchanged, as it reaches the card.
//
// ARITHMETIC is the CPU reference's (linear_cpu.cpp): a GEMV row dequantises its weight to f32 and
// accumulates f32 products in double, rounding once to f32 - so a share's partial is the reference's own
// arithmetic over the share's rows, and card + cpu is the unsplit FFN to within the split's one extra
// rounding (E1).  ONE body (cpu_slice_body.inc) is compiled once per x86 tier - scalar, AVX1, AVX2,
// AVX-512 - and the dot product's order is fixed (eight accumulators over strided groups, a fixed final
// tree), so every tier gives the same bits and the tier a CPU runs never changes an answer (DS4's rule).
// The dequant is linear_body.inc's, shared by every tier.
//
// THREADS parallelise over the share's independent outputs (the gate/up columns, then the down rows);
// each output is one thread's, so the thread count never changes a bit either.  The weights are read
// from ordinary host RAM - never pinned (the plan's "host RAM not pinned").
#pragma once

#include "saguaro/kernels/glimmer_linear.hpp"

#include <cstdint>

namespace glimmer::kernels {

// gl0-4-shared moved the linear rows to maya::kernels (include/saguaro/kernels/glimmer_linear.hpp); the
// slice's calls and the type ids its tests name unqualified stay as the job wrote them.
using maya::kernels::kF32;
using maya::kernels::kF16;
using maya::kernels::kQ4_0;
using maya::kernels::kQ5_0;
using maya::kernels::kQ8_0;
using maya::kernels::kQ3_K;
using maya::kernels::kQ4_K;
using maya::kernels::kQ5_K;
using maya::kernels::kQ6_K;
using maya::kernels::kIQ4_NL;
using maya::kernels::kIQ4_XS;
using maya::kernels::kQ2_0;
using maya::kernels::min_n_in;
using maya::kernels::q8_1_bytes;
using maya::kernels::q8_1_row_bytes;
using maya::kernels::quantize_q8_1;
using maya::kernels::supported;
using maya::kernels::weight_bytes;

/// The x86 tiers this library compiles, in the order a CPU is checked.  kCpuSliceAuto picks the best
/// this CPU runs (cpu_slice.cpp's CPUID detect); the rest force one, which is what the tier-parity test
/// runs to prove the tiers are bit-identical.
enum CpuSliceTier {
    kCpuSliceAuto = -1,
    kCpuSliceScalar = 0,   ///< the baseline x86-64 build; the order every tier reproduces
    kCpuSliceAvx1,         ///< AVX (128-bit)
    kCpuSliceAvx2,         ///< AVX2 + FMA (256-bit)
    kCpuSliceAvx512,       ///< AVX-512F + BW (512-bit)
};

/// What one ffn_share call cost, for the planner (GL1.2): the wall time of the CPU's compute, which is
/// what the card's share has to overlap, and the work done.  The planner reads ms to pick the share so
/// the CPU finishes beside the card.
struct CpuSliceStats {
    double ms = 0;      ///< wall time of this share's compute
    int64_t macs = 0;   ///< multiply-accumulates done (gate + up + down over the share)
};

/// One layer's FFN share, f32 activations - the path the goldens pin and the split is measured on.
///
///   gate_w, up_w  (n_ff, n_embd) row-major of `type`; the share's rows are [j0, j1)
///   down_w        (n_embd, n_ff) row-major of `type`; the share's columns are [j0, j1)
///   x             (rows, n_embd) f32, the FFN's pre-norm output (linear.hpp's sandwich produces it)
///   act           (rows, share) f32, silu(gate) * up over the share (optional; null to skip)
///   down_partial  (rows, n_embd) f32, this share's partial down projection (the runtime sums the members')
///
///   j0, j1  the share's row range, 0 <= j0 < j1 <= n_ff
///   rows    the conversation rows (1 decode, 1..16 verify, more reads)
///   threads worker threads; 1 is the calling thread only
///   stats   optional; the compute's wall time and work
///   tier    kCpuSliceAuto (the best this CPU runs) or a forced tier
void ffn_share(int type, const void* gate_w, const void* up_w, const void* down_w, const float* x,
               float* act, float* down_partial, int64_t n_embd, int64_t n_ff, int64_t j0, int64_t j1,
               int64_t rows, int64_t threads, CpuSliceStats* stats, int tier = kCpuSliceAuto);

/// The same share through q8_1 activations - the form the real run carries (linear.hpp's quantize_q8_1
/// and swiglu's actq).  xq is q8_1 (rows, n_embd); actq (optional) gets the q8_1 form of act, which is
/// what the card's down reads of the CPU's act would be; down_partial is this share's partial down.
/// When actq is asked for, the share (j1 - j0) must be a multiple of 32 - a q8_1 block is 32 values -
/// or the call throws; the planner picks shares in rows, so it picks multiples of 32.  Without actq the
/// down reads the f32 act and any share in [0, n_ff) works, as in ffn_share.
void ffn_share_q(int type, const void* gate_w, const void* up_w, const void* down_w, const void* xq,
                 void* actq, float* down_partial, int64_t n_embd, int64_t n_ff, int64_t j0, int64_t j1,
                 int64_t rows, int64_t threads, CpuSliceStats* stats, int tier = kCpuSliceAuto);

/// The best tier this CPU runs (the dispatch ffn_share uses with kCpuSliceAuto).
int ffn_share_best_tier();

/// True when `tier` runs on this CPU (the scalar tier always does).  A forced tier the CPU cannot run is
/// refused rather than silently downgraded, so the parity test cannot compare a tier it did not run.
bool ffn_share_tier_ok(int tier);

}  // namespace glimmer::kernels