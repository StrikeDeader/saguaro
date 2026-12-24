// src/kernels/cpu/sm61_grp_exact_test.cpp - PLAN-sm61-q5k-q6k-experts step 1's CPU emulation test: the exact
// sm61_grp_kernel (sm61_expert_grp.cuh, 1.4: row_dot's tree on the staged rows) against row_dot's own tree, BIT
// FOR BIT, per type - Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8) - gate/up (n_embd 2048) and down (n_ff 512), on
// random blocks.  Two host mirrors of device code, compiled with -ffp-contract=off so neither side contracts:
//
//   * row_dot_ref  - native_gu_kernel / native_down_kernel's per (row, entry) product: row_dot (iq_kernels.cu:836,
//     32 lanes, call k = lane, lane + 32, ... in order) + warp_sum (xor 16, 8, 4, 2, 1, snapshot semantics).
//   * grp_exact_row - sm61_grp_kernel's arithmetic for one (row, entry): the row's bytes and the entry's q8_1
//     blocks staged (the kernel's 16-byte and byte-copy paths move the same bytes), then row_dot_subw's tree -
//     lane t's P = 32 / W streams of F::dot's calls k = k0 + W v + t in ascending k0, the streams combined as
//     warp_sum's xor 16 and xor 8 do, then the xor W/2 .. 1 tail.
//
// The two call Fmt<T>::dot - the very function each device kernel calls - on the same bytes, so the bitwise
// comparison is the structural gate: it fails if the kernel's staging, stream pattern, combine or tail ever
// departs from row_dot's, per type and half.  It does NOT check the device codegen (nvcc may contract an
// a += b * c into an FMA where this mirror does not): src/kernels/sm61_expert_grp_parity.cpp is the device's
// own bitwise gate against the per-entry kernels.
//
// Every product is also checked against an fp64 oracle - strata's own dequantizers (saguaro_qfn/artifact/
// dequant.hpp, transcribed from ggml) for the weights, the activations' int8 codes times their block scale
// (strata::fp16_to_fp32, the same conversion the device's __low2float / __half2float perform) - within 1e-4 of
// the SUM OF THE ABSOLUTE TERMS (the device chain's fp32 roundings scale with that, not with the signed sum,
// which can be far smaller: a near-cancelling product is not a violation).  The bound catches a mis-transcribed
// mirror (a wrong nibble pairing, a shifted scale, a dropped min term) that the two mirrors sharing a bug would
// not: those err by O(1) times the terms, not by 1e-4 of them.
//
// The vec_dot_*_q8_1 functions below are transcribed verbatim from iq_kernels.cu (lines 54-60, 354-458,
// 564-608), with the CUDA-only spellings adapted: half2 -> uint32_t (ggml_half2 under GGML_COMMON_DECL_CPP),
// __low2float / __half2float -> low2f / h2f (strata::fp16_to_fp32), __half22float2 -> low2f / high2f,
// ggml_cuda_dp4a / STRATA_DP4A -> host_dp4a and __vsubss4 -> host_vsubss4 (the byte semantics of tests/hip/
// intrinsics.cpp's dp4a_reference / signed_saturating_sub_reference: signed bytes, int32 accumulate; per-byte
// signed saturating subtract).  The union fields are read by bytes (kq_avx2.cpp's half_at pattern) because
// GGML_COMMON_DECL_CPP names them differently from the device's anonymous-union spelling.
//
// Build (scalar, no AVX; little-endian x86-64 assumed for the half-pair reads):
//   g++ -std=c++20 -O2 -ffp-contract=off -fno-strict-aliasing \
//       -I engines/qfn/include -I engines/qfn/third_party/ggml \
//       engines/qfn/src/kernels/cpu/sm61_grp_exact_test.cpp -o scratch/sm61_grp_exact_test
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include "saguaro_qfn/artifact/dequant.hpp"

namespace {

// ggml-common.h keeps these under GGML_COMMON_DECL_CUDA / _HIP / _SYCL (lines 92-172); transcribed from there.
// QK_K, QK8_0 and QK8_1 are in the common section and come from the header.
constexpr int QR4_K = 2, QI4_K = QK_K / (4 * QR4_K);   // 32
constexpr int QR5_K = 2, QI5_K = QK_K / (4 * QR5_K);   // 32
constexpr int QR6_K = 2, QI6_K = QK_K / (4 * QR6_K);   // 32
constexpr int QR8_0 = 1, QI8_0 = QK8_0 / (4 * QR8_0);   // 8
constexpr int QR8_1 = 1, QI8_1 = QK8_1 / (4 * QR8_1);   // 8
constexpr int VDR_Q4_K = 2, VDR_Q5_K = 2, VDR_Q6_K = 1, VDR_Q8_0 = 2;   // iq_kernels.cu:354

// the shapes' constants (iq_kernels.cu: kGeoN 2048, kGeoFF 512; the launch's W: gu 16, down 8)
constexpr int kN = 2048, kFF = 512;
constexpr int qk_of(int T) { return T == 8 ? QK8_0 : QK_K; }
constexpr int ipb_of(int T) {
    return T == 8 ? QI8_0 / VDR_Q8_0 : T == 14 ? QI6_K / VDR_Q6_K : QI4_K / VDR_Q4_K;   // 12 and 13 share 16 / 2
}
constexpr int step_of(int T) { return T == 8 ? VDR_Q8_0 : T == 14 ? VDR_Q6_K : VDR_Q4_K; }
constexpr int bs_of(int T) {   // bytes per block
    return T == 8 ? (int) sizeof(block_q8_0) : T == 12 ? (int) sizeof(block_q4_K)
           : T == 13 ? (int) sizeof(block_q5_K) : (int) sizeof(block_q6_K);
}
constexpr int grp_K(int T, bool GU) { return (GU ? kN : kFF) / qk_of(T) * ipb_of(T); }
constexpr int grp_W(bool GU) { return GU ? 16 : 8; }
// the kernel's static_asserts (sm61_expert_grp.cuh), per type and half
static_assert(grp_K(12, true) % 32 == 0 && grp_K(12, false) % 32 == 0, "Q4_K");
static_assert(grp_K(13, true) % 32 == 0 && grp_K(13, false) % 32 == 0, "Q5_K");
static_assert(grp_K(14, true) % 32 == 0 && grp_K(14, false) % 32 == 0, "Q6_K");
static_assert(grp_K(8, true) % 32 == 0 && grp_K(8, false) % 32 == 0, "Q8_0");
static_assert(sizeof(block_q8_1) == 36 && offsetof(block_q8_1, qs) == 4, "q8_1");
static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q5_K) == 176 && sizeof(block_q6_K) == 210 &&
                  sizeof(block_q8_0) == 34, "block sizes");

// ---- the byte semantics of the two CUDA intrinsics the dots use (tests/hip/intrinsics.cpp:96-118)
inline int32_t signed_byte(uint32_t v, int lane) { return (int8_t) ((v >> (lane * 8)) & 0xffu); }
inline int32_t host_dp4a(int32_t a, int32_t b, int32_t c) {   // __dp4a: signed bytes x signed bytes, int32 accumulate
    int64_t sum = c;
    for (int lane = 0; lane < 4; ++lane) sum += signed_byte((uint32_t) a, lane) * signed_byte((uint32_t) b, lane);
    return (int32_t) (uint32_t) sum;
}
inline int32_t host_vsubss4(int32_t a, int32_t b) {   // __vsubss4: per-byte signed saturating subtract
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane) {
        int value = signed_byte((uint32_t) a, lane) - signed_byte((uint32_t) b, lane);
        if (value < -128) value = -128;
        if (value > 127) value = 127;
        out |= ((uint32_t) value & 0xffu) << (lane * 8);
    }
    return (int32_t) out;
}

// ---- fp16: the device's __half2float / __low2float / __half22float2 on the same bits (strata::fp16_to_fp32)
inline float h2f(uint16_t h) { return strata::fp16_to_fp32(h); }
inline float low2f(uint32_t h2) { return h2f((uint16_t) (h2 & 0xffffu)); }    // __low2float: the low half
inline float high2f(uint32_t h2) { return h2f((uint16_t) (h2 >> 16)); }       // __half22float2's .y
// the union fields by bytes (GGML_COMMON_DECL_CPP names the unions `data`; the device's spelling is anonymous)
inline uint32_t ds_bits(const block_q8_1* b) { uint32_t v; std::memcpy(&v, b, 4); return v; }
inline uint32_t dm_bits(const void* blk) { uint32_t v; std::memcpy(&v, blk, 4); return v; }

// ---- llama.cpp's vecdotq.cuh helpers (iq_kernels.cu:54-60, verbatim)
inline int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
inline int get_int_b4(const void* x, const int& i32) { return ((const int*) x)[i32]; }

// ---- the four dots the grouped kernel and the per-entry kernels share (iq_kernels.cu:354-608, verbatim)
inline float vec_dot_q4_K_q8_1_impl_vmmq(const int* v, const int* u, const uint8_t* sc, const uint8_t* m,
                                         uint32_t dm4, const float* d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    for (int i = 0; i < QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = host_dp4a(v1i, u[2 * i + 1], host_dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = host_dp4a(0x01010101, u[2 * i + 1], host_dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);   // the min times the sum of the QUANTIZED activations
    }
    const float dm4x = low2f(dm4), dm4y = high2f(dm4);   // __half22float2(dm4)
    return dm4x * sumf_d - dm4y * sumf_m;
}
inline float vec_dot_q5_K_q8_1_impl_vmmq(const int* vl, const int* vh, const int* u, const uint8_t* sc,
                                         const uint8_t* m, uint32_t dm5, const float* d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
    for (int i = 0; i < QR5_K; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = host_dp4a(v0i, u[2 * i + 0], host_dp4a(v1i, u[2 * i + 1], 0));
        const int dot2 = host_dp4a(0x01010101, u[2 * i + 0], host_dp4a(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float dm5x = low2f(dm5), dm5y = high2f(dm5);   // __half22float2(dm5)
    return dm5x * sumf_d - dm5y * sumf_m;
}
// the 6-bit scales and mins of the 32-value group pair bq8_offset / 2, branchless (iq_kernels.cu:396-406)
inline void k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = (const uint16_t*) scales8;
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
    aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
inline float vec_dot_q4_K_q8_1(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_q4_K* bq4_K = (const block_q4_K*) vbq + kbx;
    int v[2];
    int u[2 * QR4_K];
    float d8[QR4_K];
    const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
    const int* q4 = (const int*) (bq4_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];
    uint16_t aux[2];
    k_scale_min(bq4_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
    for (int i = 0; i < QR4_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = low2f(ds_bits(bq8i));
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, m, dm_bits(bq4_K), d8);
}
inline float vec_dot_q5_K_q8_1(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_q5_K* bq5_K = (const block_q5_K*) vbq + kbx;
    int vl[2];
    int vh[2];
    int u[2 * QR5_K];
    float d8[QR5_K];
    const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
    const int* ql = (const int*) (bq5_K->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = (const int*) (bq5_K->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;
    uint16_t aux[2];
    k_scale_min(bq5_K->scales, bq8_offset, aux);
    const uint8_t* sc = (const uint8_t*) aux;
    const uint8_t* m = sc + 2;
    for (int i = 0; i < QR5_K; ++i) {
        const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = low2f(ds_bits(bq8i));
        const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return vec_dot_q5_K_q8_1_impl_vmmq(vl, vh, u, sc, m, dm_bits(bq5_K), d8);
}
inline float vec_dot_q6_K_q8_1_impl_mmvq(const int vl, const int vh, const int* u, const int8_t* scales,
                                         const float d, const float* d8) {
    float sumf = 0.0f;
    for (int i = 0; i < QR6_K; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = host_vsubss4(vil | vih, 0x20202020);   // vi = (vil | vih) - 32
        sumf += d8[i] * (host_dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}
inline float vec_dot_q6_K_q8_1(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_q6_K* bq6_K = (const block_q6_K*) vbq + kbx;
    const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
    const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
    const int vl = get_int_b2(bq6_K->ql, iqs);
    const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
    const int8_t* scales = bq6_K->scales + scale_offset;
    int u[QR6_K];
    float d8[QR6_K];
    for (int i = 0; i < QR6_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
        d8[i] = low2f(ds_bits(&bq8_1[bq8_offset + 2 * i]));
    }
    return vec_dot_q6_K_q8_1_impl_mmvq(vl, vh, u, scales, h2f(bq6_K->d), d8);
}
inline float vec_dot_q8_0_q8_1(const void* vbq, const block_q8_1* bq8_1, const int& kbx, const int& iqs) {
    const block_q8_0* bq8_0 = (const block_q8_0*) vbq + kbx;
    int sumi = 0;
    for (int i = 0; i < VDR_Q8_0; ++i)
        sumi = host_dp4a(get_int_b2(bq8_0->qs, iqs + i), get_int_b4(bq8_1->qs, iqs + i), sumi);
    const float d8_0 = h2f(bq8_0->d), d8_1 = low2f(ds_bits(bq8_1));
    return d8_0 * d8_1 * ((float) sumi);
}

// Fmt's mirror (iq_kernels.cu:751-787): the same qk / ipb / step and the same dot call per type
template<int T> struct FmtH;
template<> struct FmtH<8> {
    static constexpr int qk = QK8_0, ipb = QI8_0 / VDR_Q8_0, step = VDR_Q8_0;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q8_0_q8_1(v, y, kbx, iqs); }
};
template<> struct FmtH<12> {
    static constexpr int qk = QK_K, ipb = QI4_K / VDR_Q4_K, step = VDR_Q4_K;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q4_K_q8_1(v, y, kbx, iqs); }
};
template<> struct FmtH<13> {
    static constexpr int qk = QK_K, ipb = QI5_K / VDR_Q5_K, step = VDR_Q5_K;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q5_K_q8_1(v, y, kbx, iqs); }
};
template<> struct FmtH<14> {
    static constexpr int qk = QK_K, ipb = QI6_K / VDR_Q6_K, step = VDR_Q6_K;
    static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) { return vec_dot_q6_K_q8_1(v, y, kbx, iqs); }
};

// ---- the per-entry kernels' product: row_dot (iq_kernels.cu:836) over all 32 lanes + warp_sum (:824).
// Every lane's value comes out of warp_sum, so lane 0's is the kernel's (the per-entry kernels write s * 1.0f,
// which is s to the bit; the grouped kernel writes s).
template<int T> float row_dot_ref(const uint8_t* row, const block_q8_1* x, int nb) {
    using F = FmtH<T>;
    float lane_v[32];
    for (int l = 0; l < 32; ++l) {
        float s = 0.0f;
        for (int k = l; k < nb * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
        }
        lane_v[l] = s;
    }
    for (int o = 16; o > 0; o >>= 1) {   // warp_sum: v += __shfl_xor_sync(0xffffffff, v, o) - snapshot semantics
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = lane_v[l] + lane_v[l ^ o];
        std::memcpy(lane_v, next, sizeof(lane_v));
    }
    return lane_v[0];
}

// ---- sm61_grp_kernel's arithmetic for one (row, entry): stage the row's bytes and the entry's NACT q8_1
// blocks (the kernel's 16-byte and byte-copy staging paths move the same bytes), then row_dot_subw's tree
// (iq_kernels.cu:1810): lane t's P = 32 / W streams of the calls k = k0 + W v + t in ascending k0 - F::dot on
// the staged bytes, the very calls row_dot makes - then the streams combined as warp_sum's xor 16 and xor 8 do
// (__fadd_rn's plain adds on the host), then the xor W/2 .. 1 tail.  W is the launch's (gu 16, down 8).
template<int T> float grp_exact_row(const uint8_t* row, const block_q8_1* xrow, bool GU) {
    using F = FmtH<T>;
    const int NIN = GU ? kN : kFF;
    const int NB = NIN / F::qk, ROW = NB * bs_of(T), NACT = NIN / 32, K = NB * F::ipb;
    const int W = grp_W(GU), P = 32 / W;
    std::vector<uint8_t> s_w((size_t) ROW);
    std::memcpy(s_w.data(), row, (size_t) ROW);
    std::vector<block_q8_1> s_x(xrow, xrow + NACT);
    float out[32];
    for (int t = 0; t < W; ++t) {
        float p[4];
        for (int v = 0; v < P; ++v) p[v] = 0.0f;
        for (int v = 0; v < P; ++v) {
            for (int k0 = 0; k0 < K; k0 += 32) {
                const int k = k0 + W * v + t;
                if (k0 + W * v + W <= K || k < K) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    p[v] += F::dot(s_w.data(), s_x.data() + kbx * (F::qk / 32), kbx, iqs);
                }
            }
        }
        // the combine: __fadd_rn's tree, plain adds on the host (-ffp-contract=off)
        out[t] = W == 16 ? p[0] + p[1] : (p[0] + p[2]) + (p[1] + p[3]);
    }
    for (int o = W / 2; o > 0; o >>= 1) {   // the xor tail, snapshot semantics, within the W-lane row
        float next[32];
        for (int t = 0; t < W; ++t) next[t] = out[t] + out[t ^ o];
        std::memcpy(out, next, (size_t) W * sizeof(float));
    }
    return out[0];
}

// ---- the fp64 oracle: strata's dequantizers for the row, the activations' codes x their block scale
void dequant_row(int T, const uint8_t* row, int NIN, float* wdq) {
    const int NB = NIN / qk_of(T);
    for (int b = 0; b < NB; ++b) {
        const uint8_t* blk = row + (size_t) b * bs_of(T);
        if (T == 8) strata::dequantize_q8_0(blk, wdq + b * 32);
        else if (T == 12) strata::dequantize_q4_K(blk, wdq + b * 256);
        else if (T == 13) strata::dequantize_q5_K(blk, wdq + b * 256);
        else strata::dequantize_q6_K(blk, wdq + b * 256);
    }
}
// ---- random data
struct Rng {
    uint64_t s;
    uint32_t next() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return (uint32_t) ((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
};
// a finite fp16, biased exponent 17..23 (magnitudes 4 .. 256), random mantissa; positive on request
uint16_t rand_scale(Rng& r, bool positive) {
    const uint32_t e = 17 + r.next() % 7;
    const uint32_t m = r.next() & 0x3ffu;
    const uint32_t sign = positive ? 0u : (r.next() & 1u);
    return (uint16_t) ((sign << 15) | (e << 10) | m);
}
// the group's weight rows: random bytes, then finite fp16 scales over the type's scale fields
void fill_blob(int T, uint8_t* blob, size_t rows, size_t ROW, Rng& r) {
    const size_t BSZ = (size_t) bs_of(T), NB = ROW / BSZ;
    for (size_t i = 0; i < rows * ROW; ++i) blob[i] = (uint8_t) r.next();
    for (size_t bi = 0; bi < rows * NB; ++bi) {
        uint8_t* blk = blob + bi * BSZ;
        if (T == 12 || T == 13) {   // dm @0: d positive, dmin either sign
            const uint32_t dm = (uint32_t) rand_scale(r, true) | ((uint32_t) rand_scale(r, false) << 16);
            std::memcpy(blk, &dm, 4);
        } else if (T == 14) {       // d @208
            const uint16_t d = rand_scale(r, true);
            std::memcpy(blk + 208, &d, 2);
        } else {                    // Q8_0: d @0
            const uint16_t d = rand_scale(r, true);
            std::memcpy(blk, &d, 2);
        }
    }
}
void fill_x(std::vector<block_q8_1>& x, Rng& r) {
    for (auto& b : x) {
        for (int j = 0; j < 32; ++j) b.qs[j] = (int8_t) r.next();
        const uint32_t ds = (uint32_t) rand_scale(r, true) | ((uint32_t) rand_scale(r, true) << 16);
        std::memcpy(&b, &ds, 4);   // the union's first 4 bytes: ds (d, then the unused s)
    }
}

// one type, both halves: every (row, entry) pair of the shape's rows against one group's 3 entries
template<int T> void run_type(const char* tname, Rng& rng, int& failures) {
    for (bool GU : {true, false}) {
        const int NIN = GU ? kN : kFF, NACT = NIN / 32;
        const int NB = NIN / qk_of(T), ROW = NB * bs_of(T), rows = GU ? 2 * kFF : kN;
        const int W = grp_W(GU), K = grp_K(T, GU);
        const int NENT = 3;   // one group's entries: the arithmetic is per (row, entry); staging differs per entry
        std::vector<uint8_t> blob((size_t) rows * ROW);
        fill_blob(T, blob.data(), (size_t) rows, (size_t) ROW, rng);
        std::vector<block_q8_1> x((size_t) NENT * NACT);
        fill_x(x, rng);
        std::vector<float> wdq((size_t) NIN);
        size_t bitwise_mismatch = 0;
        double worst_rel = 0.0, worst_sumrel = 0.0;
        size_t oracle_violations = 0;
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = blob.data() + (size_t) r * ROW;
            dequant_row(T, row, NIN, wdq.data());
            for (int e = 0; e < NENT; ++e) {
                const block_q8_1* xrow = x.data() + (size_t) e * NACT;
                const float got = grp_exact_row<T>(row, xrow, GU);
                const float ref = row_dot_ref<T>(row, xrow, NB);
                if (std::memcmp(&got, &ref, 4) != 0) ++bitwise_mismatch;
                // the oracle: the dequantized weights against the codes x the block scale, in fp64.  The bound is
                // cancellation-aware: the device chain's fp32 roundings scale with the SUM OF THE ABSOLUTE TERMS
                // (the signed sum can be far smaller than they are), so a near-zero product is not a violation.
                double acc = 0.0, sum_abs = 0.0;
                for (int kb = 0; kb < NACT; ++kb) {
                    const double d8 = (double) strata::fp16_to_fp32((uint16_t) (ds_bits(&xrow[kb]) & 0xffffu));
                    for (int j = 0; j < 32; ++j) {
                        const double term = (double) wdq[(size_t) kb * 32 + j] * (d8 * (double) xrow[kb].qs[j]);
                        acc += term;
                        sum_abs += std::fabs(term);
                    }
                }
                const double err = std::fabs((double) got - acc);
                const double rel = err / (std::fabs(acc) + 1.0);
                const double sumrel = err / (sum_abs + 1.0);
                if (rel > worst_rel) worst_rel = rel;
                if (sumrel > worst_sumrel) worst_sumrel = sumrel;
                if (sumrel > 1e-4) ++oracle_violations;
            }
        }
        const size_t pairs = (size_t) rows * NENT;
        const bool ok = bitwise_mismatch == 0 && oracle_violations == 0;
        if (!ok) ++failures;
        std::printf("  %-5s %-4s: %5zu (row, entry) pairs, K %3d, W %2d, P %d, row %5d B, s_x %4d B:"
                    " bitwise mismatches %zu, oracle violations %zu, worst rel %.3e, worst rel-to-terms %.3e  [%s]\n",
                    tname, GU ? "gu" : "down", pairs, K, W, 32 / W, ROW, NACT * (int) sizeof(block_q8_1),
                    bitwise_mismatch, oracle_violations, worst_rel, worst_sumrel, ok ? "ok" : "FAIL");
    }
}

} // namespace

int main() {
    Rng rng{0x2545F4914F6CDD1Dull};
    int failures = 0;
    std::printf("sm61_grp_exact_test: the exact sm61_grp_kernel (row_dot's tree on the staged rows) vs row_dot,"
                " bit for bit, + an fp64 oracle within 1e-4 of the sum of the absolute terms\n");
    run_type<12>("Q4_K", rng, failures);
    run_type<13>("Q5_K", rng, failures);
    run_type<14>("Q6_K", rng, failures);
    run_type<8>("Q8_0", rng, failures);
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}