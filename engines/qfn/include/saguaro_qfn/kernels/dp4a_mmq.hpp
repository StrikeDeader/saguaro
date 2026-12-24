// include/saguaro_qfn/kernels/dp4a_mmq.hpp - the Pascal (sm_60/61) int8 dp4a tiles for the prompt path's routed experts
// (SAGUARO_MMQ_DP4A=1): the arithmetic the kernel and the CPU test share, host and device.
//
// WHY.  On the Tesla P40 the prompt read of a K-quant pack dequantizes every expert to FP16 and multiplies it with
// cuBLAS at FP32 rate (the FP16 path): compute-bound at 631 tok/s (ref/SURVEY-single-card-20261203.md).  Pascal has
// no int8 tensor cores, but it has `__dp4a` (4 int8 MACs a cycle from 6.1) - the same lever llama.cpp's MMQ pulls
// where the card has no mma, and what this engine's decode already runs (native_mmvq, q8_sm60).  This path keeps the
// weights in their GGUF blocks, quantizes the activations to q8_1 per tile and accumulates the products in int32
// with dp4a, FP32 per-sub-block scales; the tiling (weights once per token tile, activations staged in shared
// memory) follows the MMQ_KQ / MMQ_DIRECT launch on sm_75 with the mma replaced by dp4a.
//
// EXACTNESS.  A new int8 product is not bit-identical to the FP16 path (different quantization, different summation)
// and not to llama.cpp's MMQ either (its vec_dot sums mma fragments in its own order).  Per the engine's rules this
// is KL-bounded and OPT-IN (SAGUARO_MMQ_DP4A=1; it changes greedy tokens, so - like GDN_CHUNK - it can only be
// judged with tools/qfn/kl.py, and it never joins an exact arch-default table).  What IS pinned: the expression and
// the order, shared verbatim by the kernel and the CPU reference here -
//   * the q8_1 activation block: d32 = amax / 127 in FP32 (amax over fabsf in index order), the codes DIVIDING
//     that FP32 d32 in double, rounded half to even and clamped to [-128, 127] (quantize_act.cu's rules 1-2:
//     divide by the FP32 d32 and in double - an FP32 divide or reciprocal shifts every quant near a .5
//     boundary), the block stores d as fp16 and s = the dequantized sum q * d16 (rule 3);
//   * the per-sub-block product: i32 = sum_k a_k * w_k over the 32 codes in ascending k (dp4a chains, integer,
//     order-free by construction), sa = sum_k a_k the same way;
//   * the FP32 combine, sub-blocks in ascending order, per sub-block: acc = fmaf(da * (d * sc), (float) i32,
//     acc) then acc = fmaf(-(da * (dmin * m)), (float) sa, acc) - the activation block's fp16 d and the q term
//     before the min term, explicit fmaf everywhere (the host build must not contract a mul+add into a different
//     chain: -ffp-contract=off for the test, __fmaf_rn on the device).
// The block layouts are llama.cpp's (third_party/ggml/ggml-common.h: QK_K = 256, one q8_1 group of 32 values per
// K-quant sub-block, two 16-value scale groups of a Q6_K block per q8_1 group, Q5_1/Q8_0 blocks are one 32-value
// group; the value-to-byte orders are include/saguaro_qfn/artifact/dequant.hpp's, since that is the dequantizer that
// loads the model).  No CUDA names escape the device branches, so the CPU test includes this header directly.
#pragma once

#include "saguaro_qfn/kernels/dp4a.hpp"
#include "saguaro_qfn/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>

#ifndef STRATA_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_HD __host__ __device__
#else
#define STRATA_HD
#endif
#endif

namespace strata::kernels {
namespace dp4a {

/// The weight types this path tiles.  Mapped from ggml_type ids by the kernel's launcher (the ids come from the
/// pinned fork's ggml.h: Q4_K = 12, Q5_K = 13, Q6_K = 14, Q5_1 = 7, Q8_0 = 8); the tests use this enum directly.
enum Kind { KIND_Q4_K, KIND_Q5_K, KIND_Q6_K, KIND_Q5_1, KIND_Q8_0 };

constexpr int QK_KV = 256;    // values per K-quant weight block (QK_K)
constexpr int QK_G1 = 32;     // values per q8_1 group / per Q5_1 / Q8_0 block
constexpr int TILE_ROWS = 64;  // weight rows a tile block owns
constexpr int TILE_TOK = 32;   // token columns it owns (one per lane)

/// Bytes in one weight block of `kind`: the field sums of ggml-common.h's structs - Q4_K {d,dmin,scales[12],qs[128]}
/// = 4+12+128 = 144, Q5_K {...,qh[32],qs[128]} = 4+12+32+128 = 176, Q6_K {ql[128],qh[64],scales[16],d} = 210,
/// Q5_1 {d,dmin,h,qs[16]} = 24, Q8_0 {d,qs[32]} = 34.  The kernel's strides, the bench and the CPU test derive
/// every block stride from THIS one constant, and src/kernels/cuda/dp4a_mmq.cu static_asserts each entry against
/// `sizeof(block_q*_K)` - the assert that the 208-for-Q5_K mix-up should have tripped.
STRATA_HD constexpr int block_bytes(int kind) {
    return kind == KIND_Q4_K ? 144 : kind == KIND_Q5_K ? 176 : kind == KIND_Q6_K ? 210 :
           kind == KIND_Q5_1 ? 24 : 34;
}

/// dp4a over the four signed bytes of two words: __dp4a on the device pass (dp4a.hpp's wrapper below sm_61),
/// the byte-wise reference on the host pass - the contract dp4a.hpp states for its own vmad fallback.
STRATA_HD inline int dot4(int a, int b, int c) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return STRATA_DP4A(a, b, c);
#else
    int r = c;
    r += static_cast<int>(static_cast<signed char>(a & 0xFF)) * static_cast<int>(static_cast<signed char>(b & 0xFF));
    r += static_cast<int>(static_cast<signed char>((a >> 8) & 0xFF)) * static_cast<int>(static_cast<signed char>((b >> 8) & 0xFF));
    r += static_cast<int>(static_cast<signed char>((a >> 16) & 0xFF)) * static_cast<int>(static_cast<signed char>((b >> 16) & 0xFF));
    r += static_cast<int>(static_cast<signed char>((a >> 24) & 0xFF)) * static_cast<int>(static_cast<signed char>((b >> 24) & 0xFF));
    return r;
#endif
}

/// A 32-value q8_1 block as llama.cpp lays it out: {fp16 d; fp16 s; int8 qs[32]}, 36 bytes.
constexpr int Q81_BYTES = 36;

STRATA_HD inline int rint_even(double v) {
#if defined(__CUDA_ARCH__)
    return static_cast<int>(__double2int_rn(v));
#else
    return static_cast<int>(std::nearbyint(v));   // default rounding mode: round-to-nearest, ties to even
#endif
}

/// Quantize 32 activation values into one q8_1 block (the rules in the header comment; device and host the same
/// expressions, so the kernel's rows and the CPU reference's rows are the same bytes).
STRATA_HD inline void q81_block(const float* x, uint8_t* blk) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    const float d32f = amax / 127.0f;   // the FP32 d32 of the contract (rule 1): the codes divide by THIS
    int32_t qs[32];
    if (amax == 0.0f) {
        for (int i = 0; i < 32; ++i) qs[i] = 0;
    } else {
        const double d32 = static_cast<double>(d32f);
        for (int i = 0; i < 32; ++i) {
            int q = rint_even(static_cast<double>(x[i]) / d32);
            if (q > 127) q = 127;      // the clamps of quantize_q8_0_block: amax bounds them unreachable
            if (q < -128) q = -128;    // against FP32 rounding of d32, and it is the engine's rule
            qs[i] = q;
        }
    }
    const uint16_t d16 = f16_from_f32(d32f);
    const float d16f = f32_from_f16(d16);
    int32_t sum = 0;
    for (int i = 0; i < 32; ++i) sum += qs[i];
    const uint16_t s16 = f16_from_f32(static_cast<float>(sum) * d16f);
    blk[0] = (uint8_t) (d16 & 0xFF);         blk[1] = (uint8_t) (d16 >> 8);
    blk[2] = (uint8_t) (s16 & 0xFF);         blk[3] = (uint8_t) (s16 >> 8);
    for (int i = 0; i < 32; ++i) blk[4 + i] = (uint8_t) (uint8_t) (int8_t) qs[i];
}

// ---- the bit layouts (integer, identical both sides) ----
// The K-quants do NOT interleave nibbles the way Q4_0/Q5_1 do: ggml packs two 32-value scale groups into every
// 32 bytes, each byte carrying one nibble from EACH group (the low nibble the even group's value, the high the
// odd's - Q4_K/Q5_K), spreads Q5_K's 5th bits over bit g of byte v%32, strides Q6_K's
// values across its ql/qh bytes with two bits per byte, and (dequant.hpp's dequantize_q5_1) puts Q5_1's value
// v<16 in the low nibble of qs[v] with bit v of h, and value 16+v in the high nibble with bit v+16.  The value
// orderings below are include/saguaro_qfn/artifact/dequant.hpp's, transcribed - the paths agree because THAT is the
// dequantizer that loads the model.
// Bit `k` of EVERY byte of `bits` spread to bit 4 of that byte (Q5_K's 5th-bit plane: value v takes bit g of byte v%32).
STRATA_HD inline uint32_t qh_per_byte(uint32_t bits, int k) {
    return ((bits >> k) & 0x01010101u) << 4u;
}
// Bits `k0 .. k0+3` of the word `bits` spread to bit 4 of the four bytes (Q5_1's 5th-bit plane: consecutive).
// The explicit shift terms are llama.cpp's own form (vecdotq.cuh's "convert 1-bit to 4-bit"); a multiply by
// 0x01010101 with a mask would only broadcast bit 0 to every byte, which is NOT a spread.
STRATA_HD inline uint32_t qh_word4(uint32_t bits, int k0) {
    const uint32_t q = (bits >> k0) & 0xFu;
    return ((q & 1u) | ((q >> 1) & 1u) << 8 | ((q >> 2) & 1u) << 16 | ((q >> 3) & 1u) << 24) << 4u;
}

// ---- K-quant block headers (offsets from ggml-common.h) ----
// Q4_K / Q5_K: {fp16 d; fp16 dmin; uint8 scales[12]; ...} - 8 groups of 32 values, each a 6-bit scale and min.
// The bit layout is dequant.hpp's get_scale_min_k4 (transcribed from ggml-quants.c), same as scale_min_k4 in
// src/kernels/cuda/dequant_bf16.cu.
STRATA_HD inline void qk_scale_min(const uint8_t* s12, int g, int& sc, int& mn) {
    if (g < 4) { sc = s12[g] & 63; mn = s12[g + 4] & 63; }
    else { sc = (s12[g + 4] & 0xF) | ((s12[g - 4] >> 6) << 4); mn = (s12[g + 4] >> 4) | ((s12[g] >> 6) << 4); }
}

/// One sub-block's FP32 combine: the q term first, then the min term - the order of the header comment.
STRATA_HD inline void fma_combine(float& acc, float scale_q, int32_t i32, float scale_m, int32_t sa) {
    acc = fmaf(scale_q, static_cast<float>(i32), acc);
    acc = fmaf(scale_m, static_cast<float>(sa), acc);
}

// ---- the block walks: the whole arithmetic of one weight block against one token's q8_1 blocks ----
// Little-endian 4-byte load built from bytes: a Q6_K block starts every 210 bytes, so a walk pointer is not
// necessarily word-aligned, and byte loads keep host and device reading the same values.
STRATA_HD inline uint32_t ld4(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
STRATA_HD inline float ld_h(const uint8_t* p) { return f32_from_f16(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8)); }

/// Q4_K / Q5_K one 32-value group g of the block: q32 the 32 nibble-bytes the group's values live in (byte l
/// holds value l's nibble, the position fixed by g's parity - two groups per 32 bytes), qh32 the 32 bytes of
/// Q5_K's 5th-bit plane (nullptr for Q4_K; value l takes bit g of byte l), the activation the qs of the token's
/// q8_1 block for the same 32 values.  scale_q multiplies the codes' sum, scale_m the activation's sum:
/// -(dmin * m) for these types.
STRATA_HD inline void sub_qk45(const uint8_t* q32, const uint8_t* qh32, int g, float scale_q, float scale_m,
                               const uint8_t* aqs, float& acc) {
    const int nsh = (g & 1) * 4;
    int32_t i32 = 0, sa = 0;
    for (int p = 0; p < 8; ++p) {
        const uint32_t x = ld4(q32 + 4 * p);
        const int a = static_cast<int>(ld4(aqs + 4 * p));
        if (qh32 != nullptr) {
            const uint32_t w = ((x >> nsh) & 0x0F0F0F0Fu) | qh_per_byte(ld4(qh32 + 4 * p), g);
            i32 = dot4(static_cast<int>(w), a, i32);
        } else {
            i32 = dot4(static_cast<int>((x >> nsh) & 0x0F0F0F0Fu), a, i32);
        }
        sa = dot4(a, 0x01010101, sa);
    }
    fma_combine(acc, scale_q, i32, scale_m, sa);
}

/// Q5_1 one 32-value block: value v<16 is the low nibble of qs[v] with bit v of h, value 16+v the high nibble
/// of qs[v] with bit v+16 (dequant.hpp's dequantize_q5_1).  w = d * q + m: the minimum ADDS.
STRATA_HD inline void sub_q51(const uint8_t* qs16, uint32_t h, float d, float m, const uint8_t* aqs, float& acc) {
    int32_t i32 = 0, sa = 0;
    for (int p = 0; p < 4; ++p) {
        const uint32_t x = ld4(qs16 + 4 * p);
        const uint32_t lo = (x & 0x0F0F0F0Fu) | qh_word4(h, 4 * p);
        const uint32_t hi = ((x >> 4) & 0x0F0F0F0Fu) | qh_word4(h, 4 * p + 16);
        const int al = static_cast<int>(ld4(aqs + 4 * p)), ah = static_cast<int>(ld4(aqs + 16 + 4 * p));
        i32 = dot4(static_cast<int>(lo), al, i32);
        i32 = dot4(static_cast<int>(hi), ah, i32);
        sa = dot4(al, 0x01010101, sa);
        sa = dot4(ah, 0x01010101, sa);
    }
    fma_combine(acc, d, i32, m, sa);
}

/// Q6_K one 16-value scale group g of the block: the group's values sit at a STRIDED byte base (ggml packs a
/// block in two 128-value halves, four 32-nibble nibble classes), 16 ql bytes at the class position, the 2-bit
/// highs at bits 2c .. 2c+1 of 16 qh bytes.  w = d * sc * (q6 - 32): the -32 folds into the integer sum exactly
/// (i16 - 32 * sa is the sum of the biased products), so one fmaf carries the group.
STRATA_HD inline void sub_q6(const uint8_t* ql16, const uint8_t* qh16, int c, float scale, const uint8_t* aqs,
                             float& acc) {
    const int nsh = (c >= 2) * 4;
    int32_t i16 = 0, sa = 0;
    for (int p = 0; p < 4; ++p) {
        const uint32_t w = ((ld4(ql16 + 4 * p) >> nsh) & 0x0F0F0F0Fu) |
                           ((ld4(qh16 + 4 * p) >> (2 * c)) & 0x03030303u) << 4;
        const int a = static_cast<int>(ld4(aqs + 4 * p));
        i16 = dot4(static_cast<int>(w), a, i16);
        sa = dot4(a, 0x01010101, sa);
    }
    acc = fmaf(scale, static_cast<float>(i16 - 32 * sa), acc);
}

/// Q8_0 one 32-value block: signed codes, one fp16 scale.
STRATA_HD inline void sub_q8(const uint8_t* w32, float scale, const uint8_t* aqs, float& acc) {
    int32_t i32 = 0;
    for (int p = 0; p < 8; ++p) i32 = dot4(static_cast<int>(ld4(w32 + 4 * p)), static_cast<int>(ld4(aqs + 4 * p)), i32);
    acc = fmaf(scale, static_cast<float>(i32), acc);
}

/// One K-quant weight block of `kind` (the q4k/q5k groups, the q6k 16-value groups, the q51 block) against the
/// token's activation blocks for those values: aqs points at the token's first activation q8_1 BLOCK (its fp16
/// d), blocks follow at Q81_BYTES.  Each group's FP32 scales carry the activation block's d (the codes' integer
/// product is exact, so the two scales compose into the one fmaf pair of fma_combine).  Block field offsets are
/// ggml-common.h's (Q4_K {d,dmin,scales,qs} 144 B, Q5_K {...,qh[32],qs} 176 B, Q6_K {ql,qh,scales,d} 210 B with
/// d LAST, Q5_1 {d,m,qh,qs} 24 B; block_bytes() carries the table).
STRATA_HD inline void block_qk(int kind, const uint8_t* blk, const uint8_t* aqs, float& acc) {
    if (kind == KIND_Q5_1) {
        const float da = ld_h(aqs);
        sub_q51(blk + 8, ld4(blk + 4), da * ld_h(blk), da * ld_h(blk + 2), aqs + 4, acc);
        return;
    }
    if (kind == KIND_Q6_K) {
        const float d = ld_h(blk + 208);
        for (int g = 0; g < 16; ++g) {
            const int c = (g % 8) / 2;   // the group's nibble class within its 128-value half (dequantize_q6_K)
            const float da = ld_h(aqs + (g / 2) * Q81_BYTES);
            sub_q6(blk + (g / 8) * 64 + 32 * (c & 1) + 16 * (g & 1),
                   blk + 128 + (g / 8) * 32 + 16 * (g & 1), c,
                   da * (d * static_cast<float>(static_cast<int8_t>(blk[192 + g]))),
                   aqs + (g / 2) * Q81_BYTES + 4 + (g % 2) * 16, acc);
        }
        return;
    }
    const float d = ld_h(blk), dmin = ld_h(blk + 2);
    const int qs_off = kind == KIND_Q5_K ? 48 : 16;
    const uint8_t* qh = kind == KIND_Q5_K ? blk + 16 : nullptr;
    for (int g = 0; g < 8; ++g) {
        int sc, mn;
        qk_scale_min(blk + 4, g, sc, mn);
        const float da = ld_h(aqs + g * Q81_BYTES);
        sub_qk45(blk + qs_off + 32 * (g / 2), qh, g, da * (d * static_cast<float>(sc)),
                 -(da * (dmin * static_cast<float>(mn))), aqs + g * Q81_BYTES + 4, acc);
    }
}

/// One Q8_0 32-value weight block against one activation block.
STRATA_HD inline void block_q8(const uint8_t* blk, const uint8_t* aqs, float& acc) {
    sub_q8(blk + 2, ld_h(aqs) * ld_h(blk), aqs + 4, acc);
}

/// The per-block dispatch the tile kernel makes: Q8_0 to `block_q8`, the K-quants and Q5_1 to `block_qk`.  The
/// CPU test walks through HERE too, so a kernel and a test cannot disagree about it - `block_qk` has no Q8_0
/// branch on purpose (its Q4_K fall-through read a 34-byte block to blk[143] and 247 bytes past the staged
/// activation row), and Q8_0 reaching a walk through `supported()`/`Context::run` means the dispatch is live.
STRATA_HD inline void block_walk(int kind, const uint8_t* blk, const uint8_t* aqs, float& acc) {
    if (kind == KIND_Q8_0) block_q8(blk, aqs, acc);
    else block_qk(kind, blk, aqs, acc);
}

// ---- the launch (host and device: the CPU test at src/kernels/dp4a_tab_test.cpp includes this header and pins
// what the launch holds, so these types stay outside the CUDA-only block below) ----

/// The pointer table's capacity - the same 16 as strata::prefill::mmq::kGatherGroupMax (moe_mmq.cu static_asserts
/// the two agree; a group is at most MMQ_GROUP experts and a group never exceeds that).
constexpr int kTabMax = 16;

/// SAGUARO_MMQ_DIRECT's per-expert base addresses, carried BY VALUE in the launch (issue #13).  A kernel argument is
/// copied into the launch's parameter buffer, so the device reads tab.p[e] from parameter space; a pointer to a HOST
/// array would be dereferenced on the device and fault (Xid 31 FAULT_PDE, "prefill copy_i32: an illegal memory
/// access" - the prompt path's table is a stack local, prefill.cpp's `mmq::WeightTab tgu, td`).  The llama.cpp MMQ
/// branch has always copied it the same way (moe_mmq.cu's `mmq_x_tab tab{}`); the dp4a tiles now do too.  128 bytes
/// of kernel parameter - nowhere near the 4 KB parameter limit of sm_61.
struct Tab {
    const void* p[kTabMax] = {};
};
static_assert(std::is_trivially_copyable<Tab>::value, "the dp4a expert table is a kernel parameter: it must copy");

/// One launch over n experts: expert e's bounds[e] .. bounds[e+1] activation rows (xq, pad512-strided) times its
/// [w_rows, w_cols] matrix into dst rows ids[row] (ld_dst floats apart).  With `has_tab`, expert e's matrix starts at
/// tab.p[e] instead of w + e * expert_bytes.
struct Launch {
    const void* w = nullptr;
    Tab tab{};
    bool has_tab = false;
    size_t expert_bytes = 0;
    int type = -1;
    int64_t w_rows = 0, w_cols = 0;
    int n = 0;
    const int32_t* bounds = nullptr;
    const int32_t* ids = nullptr;
    const void* xq = nullptr;
    float* dst = nullptr;
    int64_t ld_dst = 0;
    int64_t max_rows = 0;
};

/// Copy the caller's table into `l` BY VALUE - `l.tab.p[z] = p[z]` for z < n, `has_tab = true` - so the kernel
/// parameter holds the addresses and nothing points into the caller's array (issue #13).  `p` may be any lifetime:
/// the prompt path's is a stack local that dies before the launch is read.  n > kTabMax is a caller error (the mmq
/// layer refuses p.n > kGatherGroupMax before it gets here); entries n .. kTabMax keep their previous value.
STRATA_HD inline void set_tab(Launch& l, const void* const* p, int n) {
    for (int z = 0; z < n && z < kTabMax; ++z) l.tab.p[z] = p[z];
    l.has_tab = n > 0;
}

/// Expert `e`'s weight matrix base: `tab.p[e]` under SAGUARO_MMQ_DIRECT, else `w + e * expert_bytes`.  The tile
/// kernel calls THIS, so the CPU test pins the addressing expression the device runs and not a copy of it.
STRATA_HD inline const uint8_t* expert_base(const uint8_t* w, Tab tab, bool use_tab, int e, size_t expert_bytes) {
    return use_tab ? (const uint8_t*) tab.p[e] : w + (size_t) e * expert_bytes;
}

}  // namespace dp4a
}  // namespace strata::kernels

// ---- the CUDA-side entries (src/kernels/cuda/dp4a_mmq.cu; HIP builds get stubs) ----
#if defined(__CUDACC__) || defined(__HIPCC__)
#include <cstdint>
namespace strata::kernels::dp4a {

/// SAGUARO_MMQ_DP4A=1 and EVERY visible CUDA card is compute capability 6.x (one process, one decision, pf_wmma's
/// rule): the P40's expert products run on the dp4a tiles instead of llama.cpp's MMQ / the FP16 dequant path.
bool active();
/// The five kinds, by their ggml.h ids (the pinned fork: Q4_K 12, Q5_K 13, Q6_K 14, Q5_1 7, Q8_0 8).
bool supported(int ggml_type);
/// The types GGUF can actually store at `cols` values a row: K-quants need cols % 256 == 0, Q5_1/Q8_0 % 32.
bool shape_ok(int ggml_type, int64_t cols);

/// q8_1 activation rows in THIS path's layout: row r is block_q8_1 rows of the pad512(cols) values starting at
/// `pad512` - the same bytes q81_block writes, row i of the output from row ids[i] of x (identity when ids is null).
/// The row's blocks past cols are zeros.  `x` rows are `ld` floats apart.
void quantize(const float* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld, int64_t rows,
              int64_t pad512, void* stream);
/// Token rows quantized once and written to their k_used expert-order rows: row slot[t * k_used + k] gets row t
/// (slot the inverse of src), the same bytes quantize would write per row.
void quantize_scatter(const float* x, const int32_t* slot, const int32_t* src, void* xq, int ggml_type, int64_t cols,
                      int64_t ld, int64_t tokens, int k_used, int64_t pad512, void* stream);

void run(const Launch& l, void* stream);

}  // namespace strata::kernels::dp4a
#endif
