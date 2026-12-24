// src/ik2/ik2_pascal.cuh - saguaro-ik2's Pascal (sm_6x, k::arch_class 60) kernels: no tensor cores and FP16 math at
// 1/64 rate there, so the token path's mat-vecs get kernels of their own in FP32 (the generic scalar kernels reach
// ~55-65 % of what a P40 reads with ECC on, ~255 GB/s).  Every entry returns false where it does not take the case
// (the caller then runs the generic kernel).  NVIDIA only; each path has a switch (SAGUARO_IK2_PASCAL_EXPERTS / _Q8
// / _ATTN / _PROMPT = 0: off).  The verify window's kernels (*_block: the one-token kernels' rows for a window's members, a
// group's weights read once for them) have their own switch (SAGUARO_IK2_PASCAL_BLOCK = 0: off - drafting off).
#pragma once

#include "ik2_kernels.cuh"

#include <cstddef>
#include <cstdint>

namespace ik2::k::pascal60 {

/// the Pascal paths on this GPU (arch_class 60) and their switches (read once)
bool experts_on();
bool q8_on();
bool attn_on();
/// SAGUARO_IK2_ATTN_ROWS=1 and attn_on()'s: the verify window's rows' attention in one pass (attn_split_rows_f16) -
/// off by default until the card batch has checked it
bool attn_rows_on();
/// the verify window's kernels on this GPU (SAGUARO_IK2_PASCAL_BLOCK, on by default)
bool block_on();
/// (the window's init: this GPU a real Pascal one - compute capability 6.x by its own attributes, not arch_class()'s
///  alone, which SAGUARO_IK2_ARCH=60 lowers on newer GPUs for tests)
bool gpu_here();
/// the prompt path's dense GEMM route (no kernel of its own: matmul()'s projections go cuBLAS Sgemm on F32 upcasts
/// of the FP16 tiles - Sgemm's kernels run ~2x the FP16-input kernels' at the chunk's T on the P40; the experts stay
/// on cuBLAS FP16, whose kernels win at their per-expert shape)
bool prompt_on();

/// experts_gate_up_swiglu's job (same arguments, same h): NVFP4 or Q8_0 gate and up at C 2304 (Inkling-2-Mini's
/// width); false otherwise.
bool gate_up_swiglu(const uint8_t* const* blob, const int* tok, int S, int ty_gate, int ty_up, size_t eb0,
                    const float* x, int C, int F, const float* sg, const float* su, float gcap, float ucap, uint16_t* h,
                    const int* orow, int h_ld, const int* cls, int want, cudaStream_t s);
/// experts_down's job: NVFP4 or Q8_0 down at F 1152; false otherwise.
bool down(const uint8_t* const* blob, int S, int ty_down, size_t off_down, const uint16_t* h, int C, int F, float* y,
          const int* cls, int want, cudaStream_t s);
/// mv_q8p_conv's job (same epilogues): K a multiple of 256 in the unrolled set; false otherwise.
bool mv_q8p_conv(const int8_t* q, const uint16_t* d, int N, int K, const float* x, float* y, const MvConv& c0,
                 const MvConv& c1, const MvAlt& a0, const MvAlt& a1, cudaStream_t s);

/// attn_decode_f16_at's split launch (the same partials for attn_combine): G = 3 query heads a KV head (Inkling's 24
/// on 8); false otherwise.
bool attn_split_f16(const float* q, const float* r, const uint16_t* kc, const uint16_t* vc, int kv_cap, int H, int Hkv,
                    const int* pos, int P, float qk_scale, const float* proj, int d_rel, int window, int extent,
                    float* part, cudaStream_t s);

/// experts_gate_up_swiglu_mem's job for a window's groups (blob / n / tok / row [S][kGroupMax], x [T][C]): h [S][F]
/// - each member's rows gate_up_swiglu's to the bit, a group's weights read once for its members; false otherwise.
bool gate_up_swiglu_block(const uint8_t* const* blob, const int* n, const int* tok, const int* row, int G, int ty_gate,
                          int ty_up, size_t eb0, const float* x, int C, int F, const float* sg, const float* su,
                          float gcap, float ucap, uint16_t* h, cudaStream_t s);
/// experts_down_mem's job for a window's groups: y [S][Cy] - each member's rows down's to the bit; false otherwise.
bool down_block(const uint8_t* const* blob, const int* n, const int* row, int G, int ty_down, size_t off_down,
                const uint16_t* h, int C, int F, float* y, cudaStream_t s);

/// attn_decode_f16_at's job for a window's T queries (q rows q_ld apart, r rows r_ld, sink [T][H], pos [T] on the
/// device): each query's output attn_decode_f16_at's to the bit - the split in one launch (a block a KV head and its
/// G query heads of one query), then the combines as one; false otherwise.
bool attn_split_f16_block(const float* q, int q_ld, const float* r, int r_ld, const uint16_t* kc, const uint16_t* vc,
                          int kv_cap, int H, int Hkv, const int* pos, int T, int P, float qk_scale, const float* proj,
                          int d_rel, int window, int extent, float* part, const float* sink, float* out,
                          cudaStream_t s);

/// attn_split_f16's job for a verify window's R (1 .. 4) rows at once: a block a KV head and a split of the rows'
/// union of key ranges, each key's K and V read once for the R x G queries that may see it (a row t sees the keys at
/// most pos_d[t] and within its window; the positions on the device, pos_d[t] row t's).  q / r's rows at q_ld / r_ld
/// floats' stride; partials in the rows' [R][H][P][130] layout attn_combine_kernel reads (one combine, grid H, R);
/// scratch: R x H x P x 130 floats.  false otherwise (R above 4, the shapes, the alignments) - the caller runs the
/// per-row path.
bool attn_split_rows_f16(const float* q, int q_ld, const float* r, int r_ld, const uint16_t* kc, const uint16_t* vc,
                         int kv_cap, int H, int Hkv, const int* pos, int P, float qk_scale, const float* proj,
                         int d_rel, int window, int extent, int R, float* part, cudaStream_t s);

}  // namespace ik2::k::pascal60
