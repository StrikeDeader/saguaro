// src/ds4/ds4_q6k_mmv.hpp - the tuned dense Q6_K mat-vec's arithmetic (SAGUARO_DS4_Q6K_MMV, X11), shared between the
// device kernel (ds4_iq.cu's q6k_mmv_kernel) and its CPU test (tests/ds4_q6k_mmv_test.cpp), which runs the whole
// kernel body - the lanes' sub-block walks, the dots, the warp butterfly - for both bodies and checks them bit for bit.
//
// The dense Q6_K of a GGUF goes through ds4_iq's generic low-bit GEMV: a warp a row, lane l the sub-blocks
// kb = l, l + 32, ..., and every one of those sub-blocks decoded from a fresh pair of 9-word windows (ds4_iq.cu's
// decode<kQ6_K>).  For this type that is unpack-bound on a T4: 18 loads, two align-and-shift address setups and an
// integer multiply per 32 values, every one of them loop-variant.  But a lane's sub-blocks are one quarter of every
// fourth superblock - kb = lane + 32t keeps kb & 7 constant, and four superblocks are 840 bytes, a multiple of 4 - so
// for a lane the window addresses, the shift and the scale pair are loop-invariant: the tuned body computes them once
// per row and advances the pointers by 840 bytes a step, and the kernel drops the dispatch and the codebook barrier
// the type never uses.  The loads, the codes, the dots and the sums are the generic body's, in its order: with the
// switch off, on, and between the two bodies, a row comes out the same F32 value.
//
// The reads' envelope is the generic kernel's and unchanged: the ql window ends at the block's qh, the qh window at
// its scales, d's two bytes are the block's last; the only word read outside a block is the window's first, up to 2
// bytes before it - inside the block, or (the first superblock of a row) the bytes ds4_gguf.cu's mv start check keeps
// inside the matrix's allocation.
#pragma once

#include <saguaro/kernels/f16_bits.hpp>   // (f32_from_f16: the F16 block scale to F32, host and device, exact)

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DS4_Q6K_HD __host__ __device__
#else
#define DS4_Q6K_HD
#endif

namespace maya::ds4::q6k {

constexpr int kBlockBytes = 210;                 // (ggml's block_q6_K, 256 values)
constexpr int kLaneStep = 4 * kBlockBytes;       // (a lane's step: four superblocks, 1024 values, 840 bytes)

// the one F16 -> F32 both bodies take: f16_bits' exact arithmetic, device and host - every F16 pattern's bits are
// what __half2float gives (both are exact conversions; the generic body's h2f is __half2float) - and it needs no
// CUDA/HIP header at this point of the include order
DS4_Q6K_HD inline float f32_f16(uint16_t h) { return maya::kernels::f32_from_f16(h); }

DS4_Q6K_HD inline uint32_t ld4w(const void* p) {   // 4 bytes from a 4-byte aligned address
#if defined(__CUDACC__) || defined(__HIPCC__)
    return *(const uint32_t*) p;
#else
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
#endif
}

DS4_Q6K_HD inline uint16_t ldhw(const void* p) {   // the block scale's 2 bytes (ds4_iq.cu's h2f reads the same)
#if defined(__CUDACC__) || defined(__HIPCC__)
    return *(const uint16_t*) p;
#else
    uint16_t h;
    std::memcpy(&h, p, 2);
    return h;
#endif
}

DS4_Q6K_HD inline uint32_t funnelshr(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __funnelshift_r(lo, hi, sh);
#else
    const uint32_t s = sh & 31u;
    return s == 0u ? lo : (lo >> s) | (hi << (32u - s));
#endif
}

// __dp4a's exact 4-byte signed dot (the device's own instruction; on the host the four products, which are exact)
DS4_Q6K_HD inline int dot4(int a, int b, int acc) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __dp4a(a, b, acc);
#else
    const uint32_t ua = (uint32_t) a, ub = (uint32_t) b;
    for (int j = 0; j < 4; ++j)
        acc += (int) (int8_t) (uint8_t) (ua >> (8 * j)) * (int) (int8_t) (uint8_t) (ub >> (8 * j));
    return acc;
#endif
}

// the two F32 steps of the dot tail, named so the test can pin them: an explicit multiply (ds4_iq.cu's fmul_no_fma /
// __fmul_rn: never contracted - the CPU test builds -ffp-contract=off for the same reason) and the accumulator's fma
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
DS4_Q6K_HD inline float mul_rn(float a, float b) { return __fmul_rn(a, b); }   // (ds4_iq.cu's fmul_no_fma)
#else
DS4_Q6K_HD inline float mul_rn(float a, float b) { return a * b; }
#endif
// (fmaf: the device's fused multiply-add, correctly rounded, and the host's <cmath> one - the same value: the mv
//  kernel's accumulator step is fmaf(xd, dot, acc))
DS4_Q6K_HD inline float fma_rn(float a, float b, float c) { return fmaf(a, b, c); }

// a 32-value sub-block of a Q6_K row: 32 int8 codes (four to a word), the two 16-value int8 scales, the F16 block
// scale - ds4_iq.cu's Sub for kQ6_K (no minimum: Ty<kQ6_K>::MIN is 0)
struct Q6kSub {
    int q[8];
    int s0, s1;
    float d;
};

// the codes of one window pair: v the 6-bit value a byte, then v - 32 with no carry between the bytes (v ^ 32, the
// top two bits set where v < 32) - decode<kQ6_K>'s expression, both bodies
DS4_Q6K_HD inline void q6k_codes(const uint32_t lw[9], const uint32_t hw[9], uint32_t sh, int qt, int q[8]) {
    const uint32_t nl = (uint32_t) (4 * (qt >> 1)), nh = (uint32_t) (2 * qt);
    for (int t = 0; t < 8; ++t) {
        const uint32_t v = ((funnelshr(lw[t], lw[t + 1], sh) >> nl) & 0x0f0f0f0fu) |
                           (((funnelshr(hw[t], hw[t + 1], sh) >> nh) & 0x03030303u) << 4);
        const uint32_t lo = (~v) & 0x20202020u;
        q[t] = (int) ((v ^ 0x20202020u) | (lo << 1) | (lo << 2));
    }
}

// ---------------------------------------------------------------- the generic body (ds4_iq.cu's decode<kQ6_K>)
// one sub-block, its two 9-word windows loaded and funnel-shifted per call: the loop-variant address arithmetic the
// tuned body hoists.  The reference the tuned codes, and the whole-row outputs, must match bit for bit.
DS4_Q6K_HD inline void q6k_sub_generic(const uint8_t* __restrict__ row, int kb, Q6kSub& s) {
    const int ib = kb & 7;
    const uint8_t* b = row + (size_t) (kb >> 3) * kBlockBytes;
    const int hf = ib >> 2, qt = ib & 3;
    const uint8_t* ql = b + 64 * hf + 32 * (qt & 1);
    const uint8_t* qh = b + 128 + 32 * hf;
    const int8_t* sc = (const int8_t*) (b + 192 + 8 * hf + 2 * qt);
    const uint32_t sh = 8u * (uint32_t) ((uintptr_t) ql & 3u);   // (ql and qh: both the block's alignment)
    const uint32_t* la = (const uint32_t*) ((uintptr_t) ql & ~(uintptr_t) 3);
    const uint32_t* ha = (const uint32_t*) ((uintptr_t) qh & ~(uintptr_t) 3);
    uint32_t lw[9], hw[9];
    for (int t = 0; t < 9; ++t) {
        lw[t] = ld4w(la + t);
        hw[t] = ld4w(ha + t);
    }
    q6k_codes(lw, hw, sh, qt, s.q);
    s.s0 = sc[0];
    s.s1 = sc[1];
    s.d = f32_f16(ldhw(b + 208));
}

// ---------------------------------------------------------------- the tuned body
// the lane's loop-invariant state: for lane l the sub-blocks are kb = l + 32t, so ib = l & 7 never changes - the
// quarter, the shift (four superblocks are 840 bytes, a multiple of 4) and the scale pair are fixed by (row, lane).
struct Q6kLane {
    const uint32_t* la;   // align4(ql) of the lane's sub-blocks, stepped by 840 bytes a pass
    const uint32_t* ha;   // align4(qh), the same step
    const uint8_t* scp;   // the sub-block's two int8 scales
    const uint8_t* dp;    // the block scale's two bytes
    uint32_t sh;          // 8 * (the block's alignment mod 4): 0 or 16
    int qt;               // the quarter (0..3), constant for the lane
};

DS4_Q6K_HD inline Q6kLane q6k_lane(const uint8_t* row, int ib) {
    const int hf = ib >> 2, qt = ib & 3;
    const uint8_t* ql = row + 64 * hf + 32 * (qt & 1);
    const uint8_t* qh = row + 128 + 32 * hf;
    Q6kLane ln;
    ln.sh = 8u * (uint32_t) ((uintptr_t) ql & 3u);
    ln.la = (const uint32_t*) ((uintptr_t) ql & ~(uintptr_t) 3);
    ln.ha = (const uint32_t*) ((uintptr_t) qh & ~(uintptr_t) 3);
    ln.scp = row + 192 + 8 * hf + 2 * qt;
    ln.dp = row + 208;
    ln.qt = qt;
    return ln;
}

// the lane's next sub-block: the 9 + 9 window words from the (aligned, loop-invariant) addresses, the codes from the
// constants qt and sh.  The same bytes, the same shifts, the same codes as q6k_sub_generic's.
DS4_Q6K_HD inline void q6k_sub_tuned(const Q6kLane& ln, Q6kSub& s) {
    uint32_t lw[9], hw[9];
    for (int t = 0; t < 9; ++t) {
        lw[t] = ld4w(ln.la + t);
        hw[t] = ld4w(ln.ha + t);
    }
    q6k_codes(lw, hw, ln.sh, ln.qt, s.q);
    s.s0 = (int) (int8_t) ln.scp[0];
    s.s1 = (int) (int8_t) ln.scp[1];
    s.d = f32_f16(ldhw(ln.dp));
}

DS4_Q6K_HD inline void q6k_lane_step(Q6kLane& ln) {
    ln.la = (const uint32_t*) ((const uint8_t*) ln.la + kLaneStep);
    ln.ha = (const uint32_t*) ((const uint8_t*) ln.ha + kLaneStep);
    ln.scp += kLaneStep;
    ln.dp += kLaneStep;
}

// sub_dot's Q6_K case verbatim (ds4_iq.cu, Ty<kQ6_K>::MIN == 0 so no minimum term): the two halves' exact integer
// dots against the 32 int8 activations, then d * (s0 * lo + s1 * hi) as one explicit multiply
DS4_Q6K_HD inline float q6k_sub_dot(const Q6kSub& s, const int32_t xa[4], const int32_t xb[4]) {
    int lo = dot4(s.q[0], xa[0], 0);
    lo = dot4(s.q[1], xa[1], lo);
    lo = dot4(s.q[2], xa[2], lo);
    lo = dot4(s.q[3], xa[3], lo);
    int hi = dot4(s.q[4], xb[0], 0);
    hi = dot4(s.q[5], xb[1], hi);
    hi = dot4(s.q[6], xb[2], hi);
    hi = dot4(s.q[7], xb[3], hi);
    return mul_rn(s.d, (float) (s.s0 * lo + s.s1 * hi));
}

// one warp's row, both bodies' common frame: lane l the sub-blocks l, l + 32, ..., the accumulator in that order
// (fmaf(xd, dot, acc), mv_kernel's), then warp_sum's xor butterfly 16, 8, 4, 2, 1, then alpha * v + bias.  Dec maps a
// sub-block index to sub_dot's value for it; the device kernel runs one lane each, this runs all 32 with the values
// the shuffles would move.
template <typename Dec>
DS4_Q6K_HD inline float q6k_row(const uint8_t* __restrict__ row, const int8_t* __restrict__ xq,
                                const float* __restrict__ xd, int nsb, float alpha, float bias, Dec dec) {
    float v[32];
    for (int lane = 0; lane < 32; ++lane) {
        float acc = 0.0f;
        for (int kb = lane; kb < nsb; kb += 32)
            acc = fma_rn(xd[kb], dec(row, xq, kb), acc);   // (mv_kernel: b.xd[c * nsb + kb]: a scale a 32-value block)
        v[lane] = acc;
    }
    for (int o = 16; o > 0; o >>= 1) {
        float w[32];
        for (int l = 0; l < 32; ++l) w[l] = v[l];
        for (int l = 0; l < 32; ++l) v[l] = w[l] + w[l ^ o];
    }
    return alpha * v[0] + bias;
}

DS4_Q6K_HD inline float q6k_dot_at(const uint8_t*, const int8_t* xq, int kb, const Q6kSub& s) {
    const int32_t* xp = (const int32_t*) (const void*) (xq + (size_t) kb * 32);
    int32_t xa[4], xb[4];
    for (int j = 0; j < 4; ++j) {
        xa[j] = xp[j];
        xb[j] = xp[4 + j];
    }
    return q6k_sub_dot(s, xa, xb);
}

// the whole GEMV of one row through the generic body
DS4_Q6K_HD inline float q6k_row_generic(const uint8_t* row, const int8_t* xq, const float* xd, int nsb, float alpha,
                                        float bias) {
    return q6k_row(row, xq, xd, nsb, alpha, bias,
                   [](const uint8_t* r, const int8_t* x, int kb) {
                       Q6kSub s;
                       q6k_sub_generic(r, kb, s);
                       return q6k_dot_at(r, x, kb, s);
                   });
}

// the whole GEMV of one row through the tuned body: the lane's invariant state rebuilt at the row's start and walked
// the way the kernel's kb loop walks it (the device kernel keeps the Q6kLane alive across the loop; rebuilding it per
// sub-block here is the same addresses, a test convenience)
DS4_Q6K_HD inline float q6k_row_tuned(const uint8_t* row, const int8_t* xq, const float* xd, int nsb, float alpha,
                                      float bias) {
    return q6k_row(row, xq, xd, nsb, alpha, bias,
                   [](const uint8_t* r, const int8_t* x, int kb) {
                       // (lane l's walk starts at block l >> 3, four blocks (840 bytes) a pass: kb = l + 32t has
                       //  block (kb >> 3) = 4t + (l >> 3) and index kb & 7 = l & 7, both fixed by the lane)
                       Q6kLane ln = q6k_lane(r + (size_t) ((kb >> 3) - (kb >> 5) * 4) * kBlockBytes, kb & 7);
                       for (int t = kb >> 5; t > 0; --t) q6k_lane_step(ln);
                       Q6kSub s;
                       q6k_sub_tuned(ln, s);
                       return q6k_dot_at(r, x, kb, s);
                   });
}

}  // namespace maya::ds4::q6k
