// include/saguaro_qfn/kernels/q4_win.hpp - the mode-4 (q4_0) prompt-attention gather's window reader, shared by the
// kernel (qsa_prompt_attn.cu) and its CPU proof (q4_win_parity.cpp), as native_router_pick.hpp is for the router.
//
// The shape is Basalt's (jesdga95/basalt af804272d, MIT License, Copyright (c) 2026 Jesús Gulfo), this project's
// own code: the gather loaded each 18-byte q4_0 block with nine 2-byte __ldg's - the fp16 scale, then the code
// bytes eight at a time as 16-bit pairs; this one loads the row's two aligned 16-byte pieces around the block -
// a block's 18 bytes sit at 18 * B in its 144-byte (nine-piece) row, so pieces B and B + 1 always cover them,
// at the in-window offset 2 * B - and extracts the scale bits and the four qs words per case with constant-index
// shifts and ors.  Two aligned loads stand in for nine 2-byte ones; the neighbouring blocks' windows overlap, but
// the lanes sharing a row load the same sectors, so the row's bytes are fetched once.
//
// WHY A TEMPLATE ON B.  The extraction offset 2 * B is per lane (a thread's blocks are B = lane % 8, fixed over
// its four items because its item indices are i = t + 128 * j and 128 % 8 == 0), so the reader is a template:
// the kernel's switch on B makes each case's eight window words constant-indexed - no byte_perm, no indexed read
// of the window - at the cost of one warp-divergent pass per case.  The nibble decode downstream (element j is
// the low nibble of qs byte j minus 8, element j + 16 the high one) is the gather's own, unchanged: the same
// words in, the same codes out, bit for bit - q4_win_parity.cpp checks the eight cases against a byte-at-a-time
// reference and the whole gather, old shape against new, over random and adversarial rows.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SAGUARO_Q4W_HD __host__ __device__
#else
#define SAGUARO_Q4W_HD
#endif

#if !defined(__CUDACC__) && !defined(__HIPCC__)
// The CPU proof's TU: the window type the CUDA / HIP runtime provides over there, declared here so the proof
// checks the same q4_extract the kernel runs.  Nothing launches in the proof's TU.
struct uint4 {
    uint32_t x, y, z, w;
};
#endif

namespace strata::kernels {

/// A q4_0 block's 18 bytes as the gather consumes them: d16 the fp16 scale's bits, o the four qs words.
struct q4_win {
    uint32_t d16;
    uint32_t o[4];
};

/// The window of the block at index B: lo the row's piece B, hi piece B + 1 (the row is 144 bytes = nine aligned
/// pieces, and B <= 7 so B + 1 <= 8).  The window's bytes: lo.x 0-3, lo.y 4-7, lo.z 8-11, lo.w 12-15, hi.x 16-19,
/// hi.y 20-23, hi.z 24-27, hi.w 28-31; the block's 18 bytes sit at 2 * B (d at 2 * B, qs at 2 * B + 2).
template <int B>
SAGUARO_Q4W_HD inline q4_win q4_extract(uint4 lo, uint4 hi) {
    q4_win r;
    if constexpr (B == 0) {          // s = 0:  d at 0-1,  qs at 2-17
        r.d16 = lo.x & 0xFFFFu;
        r.o[0] = (lo.x >> 16) | (lo.y << 16); r.o[1] = (lo.y >> 16) | (lo.z << 16);
        r.o[2] = (lo.z >> 16) | (lo.w << 16); r.o[3] = (lo.w >> 16) | (hi.x << 16);
    } else if constexpr (B == 1) {   // s = 2:  d at 2-3,  qs at 4-19
        r.d16 = lo.x >> 16;
        r.o[0] = lo.y; r.o[1] = lo.z; r.o[2] = lo.w; r.o[3] = hi.x;
    } else if constexpr (B == 2) {   // s = 4:  d at 4-5,  qs at 6-21
        r.d16 = lo.y & 0xFFFFu;
        r.o[0] = (lo.y >> 16) | (lo.z << 16); r.o[1] = (lo.z >> 16) | (lo.w << 16);
        r.o[2] = (lo.w >> 16) | (hi.x << 16); r.o[3] = (hi.x >> 16) | (hi.y << 16);
    } else if constexpr (B == 3) {   // s = 6:  d at 6-7,  qs at 8-23
        r.d16 = lo.y >> 16;
        r.o[0] = lo.z; r.o[1] = lo.w; r.o[2] = hi.x; r.o[3] = hi.y;
    } else if constexpr (B == 4) {   // s = 8:  d at 8-9,  qs at 10-25
        r.d16 = lo.z & 0xFFFFu;
        r.o[0] = (lo.z >> 16) | (lo.w << 16); r.o[1] = (lo.w >> 16) | (hi.x << 16);
        r.o[2] = (hi.x >> 16) | (hi.y << 16); r.o[3] = (hi.y >> 16) | (hi.z << 16);
    } else if constexpr (B == 5) {   // s = 10: d at 10-11, qs at 12-27
        r.d16 = lo.z >> 16;
        r.o[0] = lo.w; r.o[1] = hi.x; r.o[2] = hi.y; r.o[3] = hi.z;
    } else if constexpr (B == 6) {   // s = 12: d at 12-13, qs at 14-29
        r.d16 = lo.w & 0xFFFFu;
        r.o[0] = (lo.w >> 16) | (hi.x << 16); r.o[1] = (hi.x >> 16) | (hi.y << 16);
        r.o[2] = (hi.y >> 16) | (hi.z << 16); r.o[3] = (hi.z >> 16) | (hi.w << 16);
    } else {                         // B == 7: s = 14: d at 14-15, qs at 16-31
        static_assert(B == 7, "the block index");
        r.d16 = lo.w >> 16;
        r.o[0] = hi.x; r.o[1] = hi.y; r.o[2] = hi.z; r.o[3] = hi.w;
    }
    return r;
}

}  // namespace strata::kernels