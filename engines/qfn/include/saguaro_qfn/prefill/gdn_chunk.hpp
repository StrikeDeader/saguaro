// include/saguaro_qfn/prefill/gdn_chunk.hpp - the chunked GDN prompt recurrence for Volta (sm_70), v100/gdn-chunk.
//
// The prompt recurrence (`gdn_recurrence`, src/prefill/kernels.cu) walks the chunk's tokens one by one; each
// token depends on the state left by the previous one, so the whole launch is a serial chain of T steps per
// (head, column-block).  On a V100 that chain, not the flops, is what the GDN layers cost: the arithmetic is
// O(S^2) per token and S = 128.
//
// The chunked form (the FlashQLA "gdn-chunk" structure of 1Cat-vLLM, as ported for sm_70 in llama.cpp-v100's
// ggml/src/ggml-cuda/gdn-chunk-sm70*: cumsum -> kkt -> fwd, 64-token chunks) trades the token chain for a
// CHUNK chain: inside one 64-token chunk everything runs as dense matmuls and one triangular solve, and only
// the chunks stay in order (each needs the previous chunk's state).  Same recurrence, different summation
// order - so FP32-level, NOT bit-exact against `gdn_recurrence` (the precedent: qsa_prompt_attn.hpp).
//
// THE MATH, derived from the recurrence in `saguaro_qfn/kernels/gdn.hpp` (per head; the state columns j are
// independent, so everything below is per column and can be written in matrix form over the i axis):
//
//     a_t = exp(gate_t)                              (decay)
//     W_t = a_t W_{t-1} + k_t delta_t^T              (state, i x j)
//     delta_t = beta_t (v_t - a_t k_t^T W_{t-1})
//     o_t = q_t^T W_t                                (then * rsqrtf(S) by the caller-side convention)
//
// Unrolled over a chunk (c_t = inclusive cumsum of gate inside the chunk, sigma = c_63, W_in = state at the
// chunk's first token - one step per token, no approximations):
//
//     W_t   = exp(c_t) W_in + sum_{s<=t} exp(c_t-c_s) k_s delta_s^T
//     x_t   := a_t k_t^T W_{t-1}
//           = exp(c_t) k_t^T W_in + sum_{s<t} exp(c_t-c_s) (k_t.k_s) delta_s
//     delta_t = beta_t (v_t - x_t)
//
// which is one lower-triangular solve per chunk and column:
//
//     (I + strict_lower(A)) delta = b        A[t,s] = beta_t exp(c_t-c_s) (k_t.k_s)   (s < t)
//     b_t = beta_t ( v_t - exp(c_t) k_t^T W_in )
//     o_t = exp(c_t) q_t^T W_in + sum_{s<=t} P[t,s] delta_s     P[t,s] = exp(c_t-c_s) (q_t.k_s)
//     W_out = exp(sigma) W_in + sum_s k_s exp(sigma-c_s) delta_s^T
//
// Every decay factor goes from a LATER token back to an EARLIER one - <= 1 for a real GDN gate (log-decay,
// negative) - so no exp of a positive argument is ever formed, delta stays O(beta v), and the solve is
// well-scaled in f32.  (The reference's equivalent move is its cumsum/g_rev_exp pair; its kkt kernel keeps
// the matrix decay-free and lets fwd multiply the mask in - this implementation bakes the decay into A and P
// in the kkt stage, which is the same numbers with one less pass.)
//
// The three kernels here are the same three stages as the reference:
//
//   gdn_chunk_cumsum_kernel  g_cumsum[t][h] = cumsum of gate over the chunk's 64 tokens
//   gdn_chunk_kkt_kernel     A and P = (q_t.k_s) per (chunk, head), one block each
//   gdn_chunk_fwd_kernel     one block per (head, 32 value-columns) over ALL chunks: the state slice lives in
//                            registers across chunks (chunk-serial scan), each chunk is a batch of matmuls
//
// Kernels are hand-written CUDA, FP32 throughout (the q/k staging through FP16 and the m8n8k4/wmma of the
// reference's TileLang output are a later step; nothing here depends on TileLang).  Dispatch is a runtime
// compute-capability check in `gdn_recurrence`: the default stays the recurrence everywhere, and the forced
// SAGUARO_GDN_CHUNK=1/2 switch is gated by `gdn_chunk_path_of` (G14: a forced switch that outran the gate
// on sm_61 died in a refused launch - the gate refuses it with one line instead).  The gate asks the
// DEVICE how much dynamic shared memory it will actually give a block
// (`cudaDevAttrMaxSharedMemoryPerBlockOptin`), not a compute-capability table - the P40 re-check showed
// why: capability 6.x has no opt-in above the 48 KB per-block limit, and a table that "knew" sm_6x had a
// 64 KB ceiling died the request a second time.
#pragma once

#include <cstdint>

namespace strata::prefill {

/// Is the chunked recurrence worth dispatching to on this device?  Volta (cc 7.0) only - that is where the
/// token chain hurts and where this was measured; every other architecture keeps the existing recurrence.
bool gdn_chunk_available();

/// The chunked path's geometry and the dynamic shared memory its launches ask for.  The gate below tests
/// these against the device's own opt-in ceiling, and src/prefill/gdn_chunk.cu opts in and launches with
/// these same constants - one definition, so a tile resize moves the kernel, the opt-in and the gate
/// together (kGdnChunkWmmaSmem is the WMMA_SMEM formula: Ks/Qs f16, W16 f16, Ug f32, As/Ps f16, dlt f32 + f16).
constexpr int kGdnChunkS = 128;   // the head dim (the recurrence's S)
constexpr int kGdnChunkCH = 64;   // tokens per chunk (the reference's chunk)
constexpr int kGdnChunkNS = 32;   // value columns per fwd CTA
constexpr int kGdnChunkKktSmem = 2 * kGdnChunkCH * (kGdnChunkS + 1) * 4;   // the kkt k/q tiles at stride S + 1: 66048 B
constexpr int kGdnChunkWmmaSmem = (2 * kGdnChunkCH * kGdnChunkS + kGdnChunkS * kGdnChunkNS) * 2 +
                                  kGdnChunkS * kGdnChunkNS * 4 + 2 * kGdnChunkCH * kGdnChunkCH * 2 +
                                  kGdnChunkCH * kGdnChunkNS * 4 + kGdnChunkCH * kGdnChunkNS * 2;   // 86016 B

/// G14: which chunked path can LAUNCH on a device of this runtime compute capability (major * 10 + minor,
/// 0 when the query failed) and this dynamic-shared-memory opt-in ceiling in bytes - the card's own
/// cudaDevAttrMaxSharedMemoryPerBlockOptin, 0 when that query failed?  0: neither - SAGUARO_GDN_CHUNK=1/2
/// is refused with one line and the recurrence runs; 1: the wmma path (sm_70+ instructions AND the
/// 86016 B tile within the ceiling); 2: the FP32 FMA path (the 66048 B kkt tile within the ceiling - the
/// fwd kernel's 43520 B of STATIC smem is under every arch's 48 KB static limit, so kkt is the stage
/// that decides).  Wherever 1 fits, 2 fits too: the =2 oracle runs wherever =1 does.
///
/// Two checks, and the second one follows the hardware, not a cc table (that is what the P40 re-check
/// was for): the cc gate keeps the tier Volta - wmma is sm_70+, and 6.x/72/75+ keep the recurrence as
/// before - and the CEILING is what the launch bytes are tested against, so the "can this card opt in to
/// 66048/86016 B" answer comes from the card.  Round 1 answered that from a guide-table belief that sm_6x
/// opts in to 64 KB; a real P40 reports 49152 (48 KB - the opt-in above the per-block limit arrived with
/// Volta) and refused the "packed" 65536 B tile too, dying the request a second time.  A Volta whose
/// query fails (0), or that reports less than the kkt tile, is refused as well: the forced switch must
/// never reach a launch its device cannot make - check()'s exit after a refused launch killed the
/// request at 0 tokens.
constexpr int gdn_chunk_path_of(int cc, int optin) {
    if (cc != 70) return 0;   // the measured tier, and the wmma instruction gate
    if (optin >= kGdnChunkWmmaSmem) return 1;
    if (optin >= kGdnChunkKktSmem) return 2;
    return 0;
}

/// `gdn_chunk_path_of` on the calling thread's current device - its capability and its own opt-in ceiling;
/// 0 in a build that does not compile the kernels (HIP, or a CUDA build with no pre-sm_75 architecture).
int gdn_chunk_path();

/// The current device's runtime compute capability (major * 10 + minor; 0 when the query fails).
int gdn_chunk_cc();

/// The chunked recurrence over `T` tokens (T a multiple of 64 - the caller keeps `T % 64` for the recurrent
/// kernel; `gdn_recurrence` does this itself).  Same buffers and conventions as `gdn_recurrence`, minus the
/// output norm, which the caller runs over the whole chunk as before:
///
///   state (S, h_v, S) f32, j fastest, updated in place
///   h     [T, C]      post-conv, q/k L2-normalised rows (q NOT scaled by 1/sqrt(S); this writes o/sqrt(S))
///   gate  [T, h_v]    the PRE-exp gate; beta [T, h_v] already sigmoided
///   oc    [T, h_v, S] the un-normed o * rsqrtf(S) - what `gdn_rec_cols_*` writes as `y` before the norm
///
/// FP32-level, not bit-exact against the recurrence: the same recurrence in a different summation order.
/// Scratch (A, P and the cumsum) is a grow-only static workspace, segmented so a 32k prompt does not size it.
///
/// Returns false when the call could not run - its workspace's allocation failed, or the device refused a
/// launch (the reason is printed, naming the stage and the driver's code) - instead of ending the process:
/// this runs on a layer split's per-request stage thread, where one card's refusal used to take the engine
/// with it (upstream-bugs-1211, Basalt's error-exit class).  The caller falls back to the plain recurrence.
bool gdn_chunk_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc,
                          int64_t T, void* stream);

}  // namespace strata::prefill
