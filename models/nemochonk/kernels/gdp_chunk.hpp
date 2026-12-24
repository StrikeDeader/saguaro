// models/nemochonk/kernels/gdp_chunk.hpp - the GDP mixer's chunked WY prefill (N0.4): a chunk of T tokens
// as 3T rank-1 delta updates in the DeltaProduct form, the decay applied once per token (at the token
// boundary, never inside a token's updates), the whole chunk from the state at the chunk's start.
//
// The math is gdp_step's (gdp.hpp) regrouped: the step kernel runs one token's r updates serially per
// column; the chunk form expands a chunk of n tokens into M = r*n updates, builds the chunk's Gram
// matrices once per (row, head) -
//
//   A[m][m'] = beta_m exp(c_t - c_t') (k_m . k_m')   (m' < m; the (I + A)^-1 solve's strict lower part)
//   P[t][m]  =        exp(c_t - c_t(m)) (q_t . k_m)  (t(m) <= t; the output sum)
//
// with c the inclusive cumsum of the token's pre-exp decay (c_t = sum_{s <= t} gg_s, so every decay
// factor is exp(later - earlier) <= 1 and nothing overflows), solves the deltas by forward substitution
//
//   dlt_m = beta_m (v_m - exp(c_t) u_m) - sum_{m' < m} A[m][m'] dlt_m',   u_m = k_m . S0
//
// (S0 = the state at the chunk's start), and writes
//
//   o_t   = (exp(c_t) (q_t . S0) + sum_{m: t(m) <= t} P[t][m] dlt_m) / sqrt(d)
//   S_end = exp(sigma) S0 + sum_m exp(sigma - c_t(m)) k_m dlt_m^T,   sigma = c_{n-1}
//
// which is the same recurrence gdp_step runs token by token (decay once, r rank-1 updates, readout after
// the LAST update - ref.py's gdp(), llama.cpp 3ea58b12's gated delta net), regrouped so the per-chunk
// work is matmuls.  The explicit-T variant (T = (I + A)^-1, dlt = T (beta (v - decayed u))) is the same
// solve; the sm_75 tier runs it as matmuls on FP16 hi/lo tensor cores (QFN's gdn_chunk_sm75.cuh pattern).
//
// GEOMETRY.  The family's pinned shape (d = 128, v = 64, r = 3, CH = kGdpChunkCH tokens a chunk, so
// M = kGdpChunkM = 48 updates a chunk) is a compile-time constant of the tensor-core tiers - the tile
// shapes are made of it.  The FP32 FMA tier and the CPU backend take any geometry at runtime (the tests
// run a small one); the TC tiers refuse a shape that is not the family's (gdp_chunk_tile_max says what
// a build has, the prefill guard refuses the rest - the no-op contract gdp.hpp states).
//
// LAYOUTS (token-major, the goldens' and ref.py's order; state as gdp_step's):
//
//   state (rows, d, h, v)   f32, (d, h, v) v fastest, updated in place
//   q     (T, rows, h, d)      L2-normalised (gdp_l2_norm)
//   k     (T, rows, r, h, d)   L2-normalised
//   v     (T, rows, r, h, v)   raw
//   decay (T, rows, h)      the PRE-exp value (gdp_decay_prep's output)
//   beta  (T, rows, r, h)   fractions (gdp_beta_gate's output)
//   o     (T, rows, h, v)   per-token core: o[t] == gdp_step's o for the same token, to f32 rounding
//
// T may be any length: the library owns the chunk size (kGdpChunkCH) and the last chunk is the
// remainder.  Chunks run in order, the state carrying from one to the next (a chunk-serial scan).
//
// TIERS.  Fma: the FP32 FMA scan - the CPU backend, every CUDA arch (the sm_61 / P40 tier) and HIP
// without WMMA; the math's portable reference on device.  Wmma: CUDA sm_70+, the chunk's matmuls on
// FP16 WMMA (m16n16k16, FP32 accumulate), the solve still FMA (QFN's gdn_chunk.cu wmma variant).
// Sm75: CUDA sm_75+, FP16 hi/lo mma (m16n8k8, x = hi + lo split, hi.hi + hi.lo + lo.hi - FP32-level,
// not the same bits; QFN's gdn_chunk_sm75.cuh).  HipWmma: NEW - HIP wave32 WMMA for gfx11 / gfx12
// (QFN's HIP path is the FMA scan only; DS4's amdgcn wmma pattern).  The TC tiers stage operands
// through FP16: FP32-level parity with the step kernel, not bitwise (the bars are the plan's).
//
// The tier a call runs is a parameter (no env knobs - CFG-2); gdp_chunk_path() reads the current
// device and returns the best tier it takes, gdp_chunk_path_of_*() are the rules alone (the CPU gate
// test pins them).  A tier the build or the device does not have: gdp_chunk_tile_max() says 0 and the
// prefill is a no-op (the state untouched), as gdp.hpp's guard contract states.
#pragma once

#include "nemochonk/kernels/gdp.hpp"

#include <cstdint>
#include <cstddef>
#include <initializer_list>

// The tile / workspace size helpers are read by the launch sites and the gate test (host) AND by the
// device kernels (which index the workspace by them): host+device under nvcc / hipcc, plain inline
// under g++ (the tests and the CPU backend - __CUDACC__ / __HIPCC__ are the compiler's, not the
// backend macro's, so a g++-compiled test of a CUDA build sees nothing).
#if defined(__CUDACC__) || defined(__HIPCC__)
#define NC_HD __host__ __device__
#else
#define NC_HD
#endif

namespace nemochonk::kernels {

/// Tokens per chunk - the library's, not the caller's (the last chunk is the remainder).
inline constexpr int64_t kGdpChunkCH = 16;
/// The family's pinned geometry: the tensor-core tiers' compile-time shape.
inline constexpr int64_t kGdpChunkD = 128;   ///< qk_head_dim
inline constexpr int64_t kGdpChunkV = 64;    ///< v_head_dim
inline constexpr int64_t kGdpChunkR = 3;     ///< householder updates a token
inline constexpr int64_t kGdpChunkM = kGdpChunkR * kGdpChunkCH;   ///< rank-1 updates a chunk, 48
/// Chunks per launch segment (the workspace's size: SEG chunks' tiles at a time, QFN's gdn_chunk.cu).
inline constexpr int64_t kGdpChunkSEG = 32;

/// The implementation a gdp_chunk_prefill call runs.
enum class GdpChunkTier : int {
    Fma = 0,     ///< FP32 FMA scan: CPU backend, every CUDA arch (sm_61), HIP without WMMA
    Wmma = 1,    ///< CUDA sm_70+: FP16 WMMA matmuls, FP32 solve
    Sm75 = 2,    ///< CUDA sm_75+: FP16 hi/lo mma (the explicit-T DeltaProduct form)
    HipWmma = 3, ///< HIP gfx11 / gfx12 wave32 WMMA
};

/// The chunk the tier's tiles are made of (tokens): kGdpChunkCH for a tier the build has, 0 for one it
/// does not.  The backend macros are the family CMake seat's (NEMOCHONK_BACKEND_CPU / _CUDA / _HIP,
/// PUBLIC on nemochonk_kernels so a test reads the same answer the library was built with).
inline constexpr int64_t gdp_chunk_tile_max(GdpChunkTier tier) {
#if defined(NEMOCHONK_BACKEND_CUDA)
    switch (tier) {
    case GdpChunkTier::Fma:
    case GdpChunkTier::Wmma:
    case GdpChunkTier::Sm75:
        return kGdpChunkCH;
    default:
        return 0;
    }
#elif defined(NEMOCHONK_BACKEND_HIP)
    switch (tier) {
    case GdpChunkTier::Fma:
        return kGdpChunkCH;
    case GdpChunkTier::HipWmma:
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
        return kGdpChunkCH;
#else
        return 0;
#endif
    default:
        return 0;
    }
#else
    return tier == GdpChunkTier::Fma ? kGdpChunkCH : 0;   // the CPU backend: Fma only
#endif
}

// ---- the workspace's and tiles' byte sizes: ONE definition the launch sites, the opt-in gates and the
// gate test all read (the gdn_chunk_arch_gate_test.cpp lesson: a re-declared copy stays green while the
// real tile drifts).

/// The FMA tier's kkt shared tile: the chunk's k rows (M) and q rows (CH), f32, padded rows (d + 1:
/// the Gram's row-strided reads then land on distinct banks), at runtime d.  33024 B at the family's d -
/// under every card's 48 KB default (d <= 192 fits).
inline constexpr int64_t gdp_chunk_kkt_smem(int64_t d) { return (kGdpChunkM + kGdpChunkCH) * (d + 1) * 4; }

/// The FMA tier's global A / P tiles per (chunk, row, head), f32 elements: A M x M (the strict lower
/// part live, the rest zero) + P CH x M, at runtime r (M = r * CH).
NC_HD inline constexpr int64_t gdp_chunk_ap_elems(int64_t r) {
    const int64_t M = r * kGdpChunkCH;
    return M * M + kGdpChunkCH * M;
}

/// The sm_75 tier's per-(chunk, row, head) T / P tiles in halves, each tile 64 hi then 64 lo halves:
/// T as the 21 lower-triangular 8x8 tiles of the M x M grid (QFN's GT_TILES layout, tile index
/// nt*(nt+1)/2 + ki), P as all (CH/8) * (M/8) = 12 tiles of the CH x M grid, row-major (mt * (M/8) + nt)
/// with the dead ones zeroed (the staircase rule zeroes the entries, the tail the rows).
NC_HD inline constexpr int64_t gdp_chunk_sm75_tiles() {
    constexpr int64_t NT = kGdpChunkM / 8;
    return ((NT * (NT + 1)) / 2 + (kGdpChunkCH / 8) * NT) * 128;   // (21 + 12) * 128 = 4224 at the family
}
/// The sm_75 tier's per-(chunk, row, head) f32 extras: gamma (the chunk's cumsum c) + the 2 inverse scales.
inline constexpr int64_t gdp_chunk_sm75_gm_elems() { return kGdpChunkCH + 2; }

/// The WMMA / HipWmma tiers' dynamic shared tile at the family geometry: Ks / Qs the chunk's k and q
/// rows f16 (12288 + 4096), W16 the state slice f16 (8192), Ug the f32 Gram scratch (48 x 48 = 9216,
/// later the 64 x 32 U out), As / Ps f16 (4608 + 1536), dlt f32 + its f16 image (6144 + 3072), ex the
/// per-token decay factors (128): 49280 B - past every card's 48 KB default (the opt-in gate reads the
/// device's OWN ceiling, the G14 lesson), under Volta's 96 KB and T4's 64 KB, and under RDNA's 64 KB
/// LDS (no opt-in there).
inline constexpr int64_t kGdpChunkWmmaSmem = 49280;

/// The sm_75 tier's scan shared tile: k and q rows as hi/lo halves (2*M*D*2 + 2*CH*D*2 = 32768), then
/// T / P (gdp_chunk_sm75_tiles halves) and gamma / beta staged beside them ((M + CH) f32 = 256): 41472 B
/// at the family's shape - under the 48 KB default (no opt-in), one block an SM on T4 (N0.11's retuning).
inline constexpr int64_t gdp_chunk_sm75_smem() {
    return 2 * kGdpChunkM * kGdpChunkD * 2 + 2 * kGdpChunkCH * kGdpChunkD * 2 + gdp_chunk_sm75_tiles() * 2
           + (kGdpChunkM + kGdpChunkCH) * 4;
}

// ---- the dispatch rules, alone (the CPU gate test pins them; no device needed)

/// CUDA: the best tier a device of compute capability `cc` (major * 10 + minor) takes with its OWN
/// cudaDevAttrMaxSharedMemoryPerBlockOptin ceiling `optin` bytes (0 = the card said nothing: refuse the
/// TC tiers, the G14 lesson).  sm_70+ runs the WMMA tier where the tile fits; sm_75+ prefers the hi/lo
/// tier; everything below (and every ceiling that refuses) takes the FP32 FMA scan.
inline constexpr GdpChunkTier gdp_chunk_path_of_cuda(int cc, int optin) {
    if (cc < 70) return GdpChunkTier::Fma;
    if (cc >= 75 && optin >= (int) gdp_chunk_sm75_smem()) return GdpChunkTier::Sm75;
    if (optin >= (int) kGdpChunkWmmaSmem) return GdpChunkTier::Wmma;
    return GdpChunkTier::Fma;
}

/// HIP: the best tier an AMD card named `gcn` (cudaDeviceProp::gcnArchName, e.g. "gfx1201") takes;
/// `wmma_ok` is the build's MAYA_HAS_WMMA (the arch list carries a WMMA card).  gfx11 / gfx12 take the
/// new HIP WMMA tier (its tile is under RDNA's 64 KB LDS - no opt-in); every other card - and a build
/// without WMMA - takes the FP32 FMA scan.
inline constexpr GdpChunkTier gdp_chunk_path_of_hip(const char* gcn, int wmma_ok) {
    if (!wmma_ok || gcn == nullptr) return GdpChunkTier::Fma;
    for (const char* p : {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152",
                          "gfx1200", "gfx1201"}) {
        bool eq = true;
        for (int i = 0; i < 7; ++i)
            if (gcn[i] != p[i]) {
                eq = false;
                break;
            }
        if (eq) return GdpChunkTier::HipWmma;
    }
    return GdpChunkTier::Fma;
}

// ---- the launch shapes (N0.11's gfx1201 tuning pass).  The tier stays the caller's (gdp_chunk_prefill's
// parameter, gdp_chunk_path()'s device pick); a shape is the Fma tier's three launch knobs - the WMMA
// tiers run their one shape (the 128-thread / v-32-split tile is the WMMA fragment's).  One choice per
// process, resolved at load (CFG-2: no env knobs): the card batch walks the table, times each shape and
// leaves the winner selected.  kkt_block must be >= kGdpChunkM (the kkt kernel stages a row per thread);
// the table holds that.
struct GdpChunkShape {
    int scan_block;   ///< the Fma scan's threads (the grid covers v with them)
    int kkt_block;    ///< the Fma kkt's threads (64 or 128: the staging uses kGdpChunkM of them)
    int seg;          ///< chunks per launch segment (the workspace's size; 16 or 32)
};
inline constexpr GdpChunkShape kGdpChunkShapes[] = {
    {64, 128, 32},   // 0: N0.4's launches - the library's default
    {32, 128, 32},   // 1: the narrow scan - one wave a block, the grid's v split matches the WMMA tier's
    {64, 64, 16},    // 2: the small segment - half the workspace, twice the launches
};
inline constexpr int kGdpChunkNSHapes = 3;
inline int& gdp_chunk_shape_slot() {
    static int s = 0;
    return s;
}
inline void gdp_chunk_set_shape(int i) {
    gdp_chunk_shape_slot() = (i >= 0 && i < kGdpChunkNSHapes) ? i : 0;
}
inline const GdpChunkShape& gdp_chunk_shape() {
    return kGdpChunkShapes[gdp_chunk_shape_slot()];
}

/// The chunked WY prefill: T tokens of `rows` conversations through the chunk-serial scan, the state
/// updated in place, o[t] the per-token core.  `tier` picks the implementation (gdp_chunk_tile_max
/// says what the build has; gdp_chunk_path() the best the current device takes).  Pointer space
/// follows the backend: host pointers for the CPU backend, device pointers for the CUDA / HIP source
/// (gdp.hpp's convention).  A geometry the tier's tiles are not made of, a tier the build lacks,
/// rows / T <= 0: a no-op, the state untouched.  Returns false when it did not run (that no-op, or the
/// workspace could not be allocated): the caller then takes the step loop - o and the state are not written.
bool gdp_chunk_prefill(float* state, const float* q, const float* k, const float* v,
                       const float* decay, const float* beta, float* o, const GdpShapes& s, int64_t rows,
                       int64_t T, GdpChunkTier tier, void* stream);

/// The best tier the current device takes (the dispatch gdp_chunk_prefill's tier parameter would use):
/// per device, cached (a layer split runs on more than one card).  The CPU backend: Fma.
GdpChunkTier gdp_chunk_path();

/// The chunked scan's workspace on the current card (grow-only, per host thread) for reads of up to T tokens of
/// rows_h = rows x heads: the bytes, and allocated now (false: refused - the reads then take the step loop).
size_t gdp_chunk_ws_bytes(int64_t T, int64_t rows_h, GdpChunkTier tier);
bool gdp_chunk_ws_reserve(int64_t T, int64_t rows_h, GdpChunkTier tier);

}  // namespace nemochonk::kernels