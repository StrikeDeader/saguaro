// include/saguaro_qfn/kernels/rdna_mall.hpp - SAGUARO_RDNA_MALL: the Infinity Cache (MALL) residency policy on RDNA.
//
// Idea from scoria (thievyzheng/scoria, MIT, (c) 2026 WeiZheng Huang; ./ref/scoria-LICENSE, its design log
// ./ref/scoria-DESIGN.md's "mall_bench", the bench ported at tools/hip/mall_bench.hip).  Scoria measured on gfx1100
// (RX 7900 XTX, 96 MB MALL): re-reads run at 1,863 GB/s inside the MALL against ~900 GB/s from VRAM, and an 80 MB hot
// set SURVIVES a 2.8 GB stream read when the stream uses non-temporal loads (slc+dlc; 58 us re-read) but not with
// normal loads (114 us) - a normal stream evicts the hot set from the MALL, a non-temporal one does not touch it.
// The rule that follows: every main-model weight stream reads non-temporal (it is re-read once per token and would
// otherwise flush the cache every step); the deliberately cached hot set - the MTP drafter's layer and head, the
// router, the norms, the MTP K/V window - keeps normal loads and stays resident across the verify steps.  The RX
// 9070 XT / R9700 (gfx1201) has a 64 MB MALL; the hot set is sized against it in REPORT-rdna-mall-residency.md.
//
// The switch: SAGUARO_RDNA_MALL=1, off by default, and only on a gfx11 / gfx12 card (the MALL facts above are
// RDNA's; NVIDIA's L2 policy is a different mechanism and this build never turns the hint on there).  generate.cpp
// resolves it once at start (rdna_mall::init, from the device's gcnArchName) and says
// "saguaro rdna-mall: ACTIVE" on stderr when it is on - the line the card test looks for.
//
// What is wired (the engine's main weight streams for Qwen4 / Flash-Next decode, runtime `nt_w` kernel argument,
// load hints only - every output is bit-identical with the switch off and on, the value of a non-temporal load is
// the plain load's):
//   - native_bf16.cu's bf16_f32_mmvf{,_multi,_rows} kernels: the BF16 dense projections (Qwen4's trunk dense rows,
//     native_type 30) - the biggest per-token stream that is not experts.
//   - iq_kernels.cu's S27 family (S27<TY>::load's weight words, s27_gu_kernel / s27_down_kernel): the K-quant /
//     Q8_0 expert gate-up and down the SAGUARO_EXPERT_V2K path runs (the Qwen4 expert stream on gfx12, where V2K is
//     a default).
//   - native_mmvq.cu's native_small_mmvq_kernel (via small_q8_dot): the ncols = 1 Q8_0 / IQ4_NL MMVQ - the main
//     output head's ncols = 1 calls and, with the hot set marked below, everything the drafter's projections take.
//
// What stays normal, deliberately:
//   - the hot set: the MTP drafter's dense tensors (mtp.cpp marks every dense_ / dense4_ tensor base), the dflash
//     drafter's head (dmtp.cpp) - rdna_mall::mark_hot / nt_arg keeps those pointers off the NT path; the router
//     (native_router.cu), the norms (native_gr_norm.cu) and the MTP K/V window (the kv_* kernels) are not wired at
//     all, so their loads were never candidates.
//   - the streams this switch does not reach yet (each needs per-format load twins or lives in rdna-followup's
//     files - see REPORT-rdna-mall-residency.md's open questions): native_mmvq's per-format and multi-column
//     kernels, the Split / per-entry expert family (launch_gu / launch_down), the S26 family (its STRATA_NT_LOAD
//     NT=true instantiation has never been compiled by this tree's toolchain and stays NT=false), and the KQL
//     family - which on HIP already streams its staged expert rows with __ldcs, a non-temporal load (kql_stage,
//     iq_kernels.cu; rdna-followup's files, untouched here).  SAGUARO_Q8_PACKED's packed Q8_0 kernel is already
//     non-temporal on HIP (STRATA_Q8P_LOAD, native_mmvq.cu) and is a gfx12 default.
//
// The device helpers below take the flag per call: the NT path is `__ldcs`, which the HIP compat layer
// (include/saguaro/hip_compat/intrinsics.hpp, force-included by engines/qfn's HIP build) maps to
// __builtin_nontemporal_load - slc+dlc, the same hint scoria's bench measured - and the gfx906 compat build and
// CUDA builds keep the plain load (the policy never resolves on for them; the argument is simply unused there).
#pragma once

#include "saguaro_qfn/kernels/gfx_arch.hpp"

#include <cstdint>
#include <cstdlib>
#include <unordered_set>

namespace strata::kernels::rdna_mall {

// ---- host side: the policy, resolved once at start, read at dispatch -------------------------------

/// SAGUARO_RDNA_MALL=1 (any other value, unset: off).
inline bool env_requested() {
    const char* v = std::getenv("SAGUARO_RDNA_MALL");
    return v != nullptr && v[0] == '1';
}

/// The MALL policy is for RDNA: the same architecture lists the engine's runtime gates match
/// (gfx_arch.hpp - a part outside the compiled lists gets portable kernels, and a hint for a cache it does not
/// have would be noise).  gfx906 (CDNA, wave64) is not in either list.
inline bool arch_ok(const char* gcn) { return gfx_arch_is_gfx11_wmma(gcn) || gfx_arch_is_gfx12_wmma(gcn); }

inline bool& state() {
    static bool on = false;   // resolved by init() before any engine thread reads it
    return on;
}

/// generate.cpp's start: the policy is on only when asked for AND on a gfx11 / gfx12 card.
inline void init(const char* gcn) { state() = env_requested() && arch_ok(gcn); }

inline bool on() { return state(); }

/// The hot set: weight pointers whose loads stay normal (the drafter's tensors, the dflash head).  Marked at
/// load, read-only afterwards - the same shape as native_mmvq's packed registry (native_mmvq.cu's q8_packed_registry).
inline std::unordered_set<const void*>& hot_set() {
    static std::unordered_set<const void*> s;
    return s;
}

inline void mark_hot(const void* p) {
    if (p != nullptr) hot_set().insert(p);
}

inline bool hot(const void* p) { return p != nullptr && hot_set().count(p) != 0; }

/// The `nt_w` a launch passes for a weight pointer: 1 when the policy is on and the pointer is not hot-set.
inline int nt_arg(const void* weights) { return (on() && !hot(weights)) ? 1 : 0; }

// ---- device side: the load helpers ------------------------------------------------------------------

#if defined(__CUDACC__) || defined(__HIPCC__)

/// A 4-byte weight word: the non-temporal load when asked for and 4-byte aligned (the dword NT load needs no
/// alignment on AMD, but the guard keeps the hint off the addresses a 34-byte / 110-byte block stride misaligns),
/// the plain load otherwise - the same value either way.
__device__ __forceinline__ int ld_i32(const int* p, bool nt) {
#if defined(__HIPCC__) && !defined(SAGUARO_HIP_GFX906)
    if (nt && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0)) return __ldcs(p);
#else
    (void) nt;
#endif
    return *p;
}

/// The 4 bytes get_int_b2 / load_int_b2 read as a pair of 16-bit words: one aligned NT int when the address
/// allows (little-endian: the int's low half-word is x16[0], the same value the pair combines to), else the
/// pair's own two 16-bit loads in their own order.
__device__ __forceinline__ int ld_b2pair(const void* p, bool nt) {
#if defined(__HIPCC__) && !defined(SAGUARO_HIP_GFX906)
    if (nt && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0)) return __ldcs(reinterpret_cast<const int*>(p));
#else
    (void) nt;
#endif
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(p);
    return (int) x16[0] | ((int) x16[1] << 16);
}

/// The 4-byte word for a call site that keeps its own plain / __ldg branch (the bf16 MMVF family's
/// read-only-cached loads): the NT load when asked for and aligned, the plain load otherwise.
__device__ __forceinline__ uint32_t ld_u32(const uint32_t* p, bool nt) {
#if defined(__HIPCC__) && !defined(SAGUARO_HIP_GFX906)
    if (nt && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0)) return (uint32_t) __ldcs(reinterpret_cast<const int*>(p));
#else
    (void) nt;
#endif
    return *p;
}

#endif  // device

}  // namespace strata::kernels::rdna_mall
