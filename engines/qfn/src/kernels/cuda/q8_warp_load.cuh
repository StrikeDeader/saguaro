// src/kernels/cuda/q8_warp_load.cuh - the SAGUARO_HC_Q8_COALESCED weight loader of the Q8_0 hyper-connection
// read (fused_gr.cu's gr_down_q8_kernel / gr_up_q8_kernel; hc_q8_load_bench.cu carries the same loader).
//
// A Q8_0 block is 34 bytes (an fp16 scale + 32 int8 codes), so a block is never 4-byte aligned and the
// read's per-lane 2-byte loads (q8_ld16) are misaligned by construction.  Here a warp reads FOUR
// consecutive blocks - 136 bytes = 34 u32 words - from a 4-byte-aligned base (every call site's: the
// row and chunk strides are multiples of 4, static_asserts in fused_gr.cu), and the lanes take their
// 4 codes and their block's scale out of those words with __shfl_sync - every global read 4 bytes wide
// and aligned.  The outputs are byte for byte what q8_ld16 reads: the words are the block's bytes, the
// shuffles only move them.  The kernels' dot and sum orders are untouched, so the read stays bitwise.
//
// Window (4 blocks, bytes 0..135; lane = 8*bl + sub owns block bl's values 4*sub..4*sub+3):
//   word j = bytes 4j..4j+3; 34 words over 32 lanes - lanes 0 and 1 also hold words 32 and 33.
//   scale:  bytes 34*bl..+2 - one word ((34*bl)>>2), low or high half ((34*bl)>>1)&1.
//   codes:  bytes 34*bl+2+4*sub..+4:
//             bl odd  (offset 0 mod 4): one word, (34*bl+2)>>2 + sub  (32 and 33 come from lane 0 / 1)
//             bl even (offset 2 mod 4): two words, (34*bl+2)>>2 + sub and +1, the halves swapped.
//
// The half-warp variant reads a 2-block tail window (68 bytes = 17 words: the up kernel's last step
// when LR / 32 % 4 == 2, Flash-Next's) - lanes 0..16 hold the words, lanes 17..31 hold word 0 and
// discard; every lane still loads and shuffles (the full-mask shuffles need all 32).
//
// wave64 (gfx906) must not take these: the absolute-lane shuffles assume a 32-lane warp; the callers
// gate on warpSize == 32.  The bit work is checked on the CPU over random windows (scratch, bl38) and
// bitwise on the GPU by hc_q8_load_bench --check.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace strata::kernels {

/// One 4-block window (136 bytes from a 4-byte-aligned `base`): lane (bl = lane >> 3, sub = lane & 7)
/// gets its 4 codes packed little-endian into `q` and its block's fp16 scale bits (zero-extended) in
/// `dbits` - exactly q8_ld16's reads.  All 32 lanes must call it (full-mask shuffles).
__device__ __forceinline__ void q8_warp_load4(const uint8_t* base, int lane, uint32_t& q, uint32_t& dbits) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(base);
    const uint32_t w0 = w[lane];                            // words 0..31
    const uint32_t w1 = (lane < 2) ? w[32 + lane] : 0u;     // words 32, 33
    const int bl = lane >> 3, sub = lane & 7;
    const uint32_t wd = __shfl_sync(0xffffffffu, w0, (34 * bl) >> 2);
    dbits = ((34 * bl) >> 1) & 1 ? (wd >> 16) : (wd & 0xffffu);
    const int wq = (34 * bl + 2 + 4 * sub) >> 2;
    const uint32_t fa = __shfl_sync(0xffffffffu, w0, wq & 31);
    const uint32_t fb = __shfl_sync(0xffffffffu, w1, wq & 1);   // words 32, 33: lanes 0, 1
    const uint32_t wa = (wq < 32) ? fa : fb;
    const uint32_t wb = __shfl_sync(0xffffffffu, w0, (wq + 1) & 31);   // bl even: the second word (<= 26)
    q = (bl & 1) ? wa : ((wa >> 16) | (wb << 16));
}

/// The 2-block tail window (68 bytes = 17 words): as q8_warp_load4 for its two blocks.  Lanes 0..16
/// hold words 0..16, lanes 17..31 hold word 0 (in bounds; their results discard).  All 32 lanes call it.
__device__ __forceinline__ void q8_warp_load2(const uint8_t* base, int lane, uint32_t& q, uint32_t& dbits) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(base);
    const uint32_t w0 = (lane <= 16) ? w[lane] : w[0];
    const int bl = lane >> 3, sub = lane & 7;
    const uint32_t wd = __shfl_sync(0xffffffffu, w0, (34 * bl) >> 2);
    dbits = ((34 * bl) >> 1) & 1 ? (wd >> 16) : (wd & 0xffffu);
    const int wq = (34 * bl + 2 + 4 * sub) >> 2;
    const uint32_t wa = __shfl_sync(0xffffffffu, w0, wq & 31);
    const uint32_t wb = __shfl_sync(0xffffffffu, w0, (wq + 1) & 31);
    q = (bl & 1) ? wa : ((wa >> 16) | (wb << 16));
}

}  // namespace strata::kernels