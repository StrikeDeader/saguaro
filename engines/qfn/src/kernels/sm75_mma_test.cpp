// src/kernels/sm75_mma_test.cpp - the INT8 tensor-core decode experts' arithmetic, pinned on CPU (no CUDA,
// header-only): include/saguaro_qfn/kernels/sm75_mma.hpp is what the kernel (iq_kernels.cu's sm75_mma_kernel) feeds the
// mma and what the float step runs; four independent checks over random blocks, random q8_1 rows (the dp4a tiles'
// q81_block - the decode quantizer's rules) and full rows at both geometries' widths:
//
//   1. STRUCTURE: code_at's value-to-byte orders + the scale expressions reproduce dequant.hpp's floats EXACTLY
//      (memcmp) - that is the dequantizer that loads the model, so agreeing with it block for block IS agreeing
//      with the GGUF (dp4a_tile_parity's check 1, over this header's code_at).
//   2. FRAGMENTS: the m8n8k16 fragment words the kernel feeds (frag_qk45 / frag_q6 / frag_q8) equal the four
//      code_at values packed little-endian, every group, every k position - the kernel's extraction pinned against
//      the per-value reference (the mma's int32 is then the same integer the element-wise dots below compute:
//      exact, order-free).
//   3. EXACTNESS: the header's float steps convert (float)(i32 * sc), (float)(sa * mn), (float)((i16 - 32 sa) sc),
//      (float) i32 - every one exact under the bounds this check asserts over random data (worst |i32 * sc|:
//      Q5_K 32*127*31*63 = 7.9M, Q6_K 16*127*32*128 = 8.3M, both < 2^24).
//   4. TOLERANCE: the mma path's row sum (the kernel's partition - 32-value chunks, Q6_K's 16-value groups, the
//      256-value super-block folds - with the header's steps verbatim) against the canonical walk (row_dot's
//      lane-strided calls + warp_sum's butterfly, each call's float expression in iq_kernels.cu's order), and both
//      against a double reference of the same real sum.  The float scale step REGROUPS against the dp4a path (the
//      header comment's EXACTNESS: per-chunk fmas + per-super-block d/dmin folds vs per-call terms + lane-strided
//      calls + butterfly), so this is a bound, not a memcmp - the SAGUARO_MMQ_DP4A class, judged on the card with
//      tools/qfn/kl.py.  The bound: both walks round ~200 times at most, each <= 1 ulp of a partial <= the row's
//      sum T of |dequantized weight| x |dequantized activation|: 1e-3 T between them, 3e-4 T to the reference (a
//      mis-scaled or mis-grouped term is O(T/8) - three orders above).
#include "saguaro_qfn/kernels/sm75_mma.hpp"
#include "saguaro_qfn/artifact/dequant.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace sk = strata::kernels::sm75mma;
namespace dk = strata::kernels::dp4a;
using strata::fp16_to_fp32;
using strata::read_u16;

constexpr int NK = 4;
const int kTy[NK] = {sk::TY_Q4_K, sk::TY_Q5_K, sk::TY_Q6_K, sk::TY_Q8_0};
const char* kName[NK] = {"Q4_K", "Q5_K", "Q6_K", "Q8_0"};

int fail(const char* what) {
    std::fprintf(stderr, "sm75_mma_test: %s\n", what);
    std::exit(1);
}

uint16_t rnd_h(std::mt19937& rng) {   // a finite, normal fp16 (dp4a_tile_parity's: no inf/NaN/subnormal WEIGHT scales)
    std::uniform_int_distribution<int> exp_(1, 30), man(0, 1023), sgn(0, 1);
    return (uint16_t) (sgn(rng) << 15 | exp_(rng) << 10 | man(rng));
}

void random_block(uint8_t* blk, int ty, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte_(0, 255);
    for (int i = 0; i < sk::block_bytes(ty); ++i) blk[i] = (uint8_t) byte_(rng);
    if (ty == sk::TY_Q6_K) {   // d LAST
        const uint16_t d = rnd_h(rng);
        blk[208] = (uint8_t) (d & 0xFF);
        blk[209] = (uint8_t) (d >> 8);
        return;
    }
    const uint16_t d = rnd_h(rng), dm = rnd_h(rng);
    blk[0] = (uint8_t) (d & 0xFF);
    blk[1] = (uint8_t) (d >> 8);
    blk[2] = (uint8_t) (dm & 0xFF);
    blk[3] = (uint8_t) (dm >> 8);
}

std::vector<uint8_t> random_row(std::mt19937& rng, int nblocks) {   // q8_1 rows, the dp4a tiles' quantizer
    std::vector<uint8_t> row((size_t) nblocks * dk::Q81_BYTES);
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    std::vector<float> x(32);
    for (int b = 0; b < nblocks; ++b) {
        for (int i = 0; i < 32; ++i) x[i] = u(rng);
        dk::q81_block(x.data(), row.data() + (size_t) b * dk::Q81_BYTES);
    }
    return row;
}

// ---- (1) STRUCTURE: code_at + the scale expressions, against dequant.hpp's floats ----

/// The value's float in dequant.hpp's own float expressions with code_at's code (dp4a_tile_parity's value_of,
/// over this header's code_at).
float value_of(int ty, const uint8_t* b, int v) {
    const int code = sk::code_at(ty, b, v);
    if (ty == sk::TY_Q4_K || ty == sk::TY_Q5_K) {
        const int g = v / 32;
        const float d = fp16_to_fp32(read_u16(b)), mn = fp16_to_fp32(read_u16(b + 2));
        int sc, m;
        dk::qk_scale_min(b + 4, g, sc, m);   // = dequant.hpp's get_scale_min_k4
        const float d1 = d * (float) sc, m1 = mn * (float) m;
        return d1 * (float) code - m1;
    }
    if (ty == sk::TY_Q6_K) {
        const float d = fp16_to_fp32(read_u16(b + 208));
        const int8_t sc = (int8_t) b[192 + v / 16];
        return d * (float) sc * (float) (code - 32);
    }
    const float d = fp16_to_fp32(read_u16(b));
    return (float) code * d;
}

void dequant_block(int ty, const uint8_t* blk, float* out) {
    switch (ty) {
        case sk::TY_Q4_K: strata::dequantize_q4_K(blk, out); break;
        case sk::TY_Q5_K: strata::dequantize_q5_K(blk, out); break;
        case sk::TY_Q6_K: strata::dequantize_q6_K(blk, out); break;
        default: strata::dequantize_q8_0(blk, out); break;
    }
}

void check_structure(int ty, const uint8_t* blk) {
    float wref[256];
    dequant_block(ty, blk, wref);
    const int NV = sk::superblocked(ty) ? 256 : 32;   // a Q8_0 block is 32 values, not a 256-value super-block
    for (int v = 0; v < NV; ++v) {
        const float e = value_of(ty, blk, v);
        if (std::memcmp(&wref[v], &e, sizeof(float)) != 0) {
            std::fprintf(stderr, "type %d v %d: dequant %.9g vs code_at %.9g\n", ty, v, wref[v], e);
            fail("code_at x the scale expressions disagree with dequant.hpp (structure)");
        }
    }
}

// ---- (2) FRAGMENTS: the kernel's mma words against code_at ----

uint32_t pack4(int ty, const uint8_t* blk, int v0) {   // the four codes of values v0..v0+3, byte j = value v0+j
    uint32_t w = 0;
    for (int j = 0; j < 4; ++j) w |= (uint32_t) (uint8_t) sk::code_at(ty, blk, v0 + j) << (8 * j);
    return w;
}

void check_frags(int ty, const uint8_t* blk) {
    if (ty == sk::TY_Q4_K || ty == sk::TY_Q5_K) {
        for (int g = 0; g < 8; ++g)
            for (int uu = 0; uu < 32; uu += 4)
                if (sk::frag_qk45(blk, ty == sk::TY_Q5_K, g, uu) != pack4(ty, blk, 32 * g + uu))
                    fail("frag_qk45 disagrees with code_at");
    } else if (ty == sk::TY_Q6_K) {
        for (int gg = 0; gg < 16; ++gg)
            for (int uu = 0; uu < 16; uu += 4)
                if (sk::frag_q6(blk, gg, uu) != pack4(ty, blk, 16 * gg + uu))
                    fail("frag_q6 disagrees with code_at");
    } else {
        for (int uu = 0; uu < 32; uu += 4)
            if (sk::frag_q8(blk, uu) != pack4(ty, blk, uu))
                fail("frag_q8 disagrees with code_at");
    }
}

// ---- (3) EXACTNESS: the integer bounds the header's (float) conversions need ----

// The chunk / group's integer dot, element-wise and order-free (the mma's int32 is this integer).  The two
// indexings differ and must not be crossed: the activation code of row value 32c + off + t lives in q8_1 block
// c + (off + t)/32 at position (off + t) % 32 (ROW-relative), the weight code in the chunk's block at
// 32*(c&7) + off + t for the K-quants' 256-value super-block, off + t for Q8_0 whose block IS the chunk
// (BLOCK-relative).
int64_t dot_chunk(int ty, const uint8_t* blk, const uint8_t* aqs, int c, int off, int nv) {
    int64_t s = 0;
    const bool sup = sk::superblocked(ty);
    for (int t = 0; t < nv; ++t) {
        const int vr = 32 * c + off + t;
        const int vb = (sup ? 32 * (c & 7) : 0) + off + t;
        s += (int64_t) (int8_t) aqs[(vr / 32) * dk::Q81_BYTES + 4 + (vr % 32)] * sk::code_at(ty, blk, vb);
    }
    return s;
}
int64_t sa_chunk(const uint8_t* aqs, int c, int off, int nv) {
    int64_t s = 0;
    for (int t = 0; t < nv; ++t) {
        const int vr = 32 * c + off + t;
        s += (int8_t) aqs[(vr / 32) * dk::Q81_BYTES + 4 + (vr % 32)];
    }
    return s;
}

void check_exactness(int ty, const uint8_t* blk_row, const uint8_t* aqs, int rw) {
    const int XB = rw / 32;
    const bool sup = sk::superblocked(ty);
    const int BB = sk::block_bytes(ty);
    for (int c = 0; c < XB; ++c) {
        const uint8_t* blk = blk_row + (size_t) (sup ? (c >> 3) : c) * BB;
        if (ty == sk::TY_Q6_K) {
            for (int ks = 0; ks < 2; ++ks) {
                const int64_t i16 = dot_chunk(ty, blk, aqs, c, 16 * ks, 16), sa = sa_chunk(aqs, c, 16 * ks, 16);
                const int64_t sc = (int8_t) blk[192 + 2 * (c & 7) + ks];
                const int64_t t = (i16 - 32 * sa) * sc;
                if (std::llabs(t) >= (1 << 24)) fail("Q6_K's (i16 - 32 sa) sc passes 2^24 - the conversion is not exact");
            }
        } else if (ty == sk::TY_Q8_0) {
            if (std::llabs(dot_chunk(ty, blk, aqs, c, 0, 32)) >= (1 << 24))
                fail("Q8_0's i32 passes 2^24 - the conversion is not exact");
        } else {
            const int64_t i32 = dot_chunk(ty, blk, aqs, c, 0, 32), sa = sa_chunk(aqs, c, 0, 32);
            int sc, mn;
            dk::qk_scale_min(blk + 4, c & 7, sc, mn);
            if (std::llabs(i32 * sc) >= (1 << 24)) fail("Q4_K/Q5_K's i32 * sc passes 2^24 - the conversion is not exact");
            if (std::llabs(sa * mn) >= (1 << 24)) fail("Q4_K/Q5_K's sa * mn passes 2^24 - the conversion is not exact");
        }
    }
}

// ---- (4) TOLERANCE: the mma path's row sum against the canonical walk and a double reference ----

/// The mma path's row sum: the kernel's partition (32-value chunks, Q6_K's 16-value groups, the super-block folds)
/// with the header's float steps verbatim; the integer dots element-wise (the mma's int32, exact).
float mma_row(int ty, const uint8_t* blk_row, const uint8_t* aqs_row, int rw) {
    const int XB = rw / 32;
    const bool sup = sk::superblocked(ty);
    const int BB = sk::block_bytes(ty);
    float row_sum = 0.0f, acc_d = 0.0f, acc_m = 0.0f;
    for (int c = 0; c < XB; ++c) {
        const int gg = c & 7;
        const uint8_t* blk = blk_row + (size_t) (sup ? (c >> 3) : c) * BB;
        const uint8_t* ab = aqs_row + (size_t) c * dk::Q81_BYTES;
        const float d8 = sk::ld_h(ab);
        if (ty == sk::TY_Q6_K) {
            for (int ks = 0; ks < 2; ++ks) {
                sk::step_q6(acc_d, d8, (int) dot_chunk(ty, blk, aqs_row, c, 16 * ks, 16),
                            (int) sa_chunk(aqs_row, c, 16 * ks, 16), (int) (int8_t) blk[192 + 2 * gg + ks]);
            }
            if (gg == 7) {
                sk::super_q6(row_sum, sk::ld_h(blk + 208), acc_d);
                acc_d = 0.0f;
            }
        } else if (ty == sk::TY_Q8_0) {
            sk::step_q8(row_sum, sk::ld_h(blk), d8, (int) dot_chunk(ty, blk, aqs_row, c, 0, 32));
        } else {
            int sc, mn;
            dk::qk_scale_min(blk + 4, gg, sc, mn);
            sk::step_qk45(acc_d, acc_m, d8, (int) dot_chunk(ty, blk, aqs_row, c, 0, 32),
                          (int) sa_chunk(aqs_row, c, 0, 32), sc, mn);
            if (gg == 7) {
                sk::super_qk45(row_sum, sk::ld_h(blk), sk::ld_h(blk + 2), acc_d, acc_m);
                acc_d = 0.0f;
                acc_m = 0.0f;
            }
        }
    }
    return row_sum;
}

/// One canonical call's float expression, in iq_kernels.cu's order (vec_dot_q4_K_q8_1 / vec_dot_q5_K_q8_1's
/// _impl_vmmq, vec_dot_q6_K_q8_1's _impl_mmvq, vec_dot_q8_0_q8_1), over code_at's codes at the call's value
/// positions - the pairings the device's own extractions produce (the activation code of block B at position p
/// is value 32 B + p; blk / aqs point at the call's super-block (K-quants) or block (Q8_0), m = k % ipb).
float canon_call(int ty, const uint8_t* blk, const uint8_t* aqs, int m) {
    if (ty == sk::TY_Q4_K || ty == sk::TY_Q5_K) {
        // 16 values: per QR_K = 2 sub-blocks a: activation block 2*(m/4)+a = the 32-value group 2*(m/4)+a,
        // two 4-value halves at positions 4*(m%4) and 16 + 4*(m%4)
        float sumf_d = 0.0f, sumf_m = 0.0f;
        const float d = sk::ld_h(blk), dmin = sk::ld_h(blk + 2);
        for (int a = 0; a < 2; ++a) {
            const int g = 2 * (m / 4) + a;
            int sc, mn;
            dk::qk_scale_min(blk + 4, g, sc, mn);
            const uint8_t* ab = aqs + (size_t) g * dk::Q81_BYTES;
            const float d8 = sk::ld_h(ab);
            int dot1 = 0, dot2 = 0;
            for (int e = 0; e < 2; ++e)
                for (int t = 0; t < 4; ++t) {
                    const int ac = 16 * e + 4 * (m % 4) + t;   // the activation code's position in the block
                    const int v = 64 * (m / 4) + 32 * a + ac;   // the weight value (block-relative)
                    const int aq = (int) (int8_t) ab[4 + ac];
                    dot1 += sk::code_at(ty, blk, v) * aq;
                    dot2 += aq;
                }
            sumf_d += d8 * (float) (dot1 * sc);
            sumf_m += d8 * (float) (dot2 * mn);
        }
        return d * sumf_d - dmin * sumf_m;
    }
    if (ty == sk::TY_Q6_K) {
        // 8 values: per QR6_K = 2 sub-blocks i: activation block bo + 2i at positions 4*(m%8) + t (get_int_b4's
        // four bytes), the signed per-16-value-group scale at 8*(m/16) + (m%16)/4 + 4i - the group v/16 of each
        // value lands in (the ql/qh byte layout pairs them; v = 32*(bo+2i) + 4*(m%8) + t)
        float sumf = 0.0f;
        const float d = sk::ld_h(blk + 208);
        const int bo = 4 * (m / 16) + (m % 16) / 8;
        for (int i = 0; i < 2; ++i) {
            const uint8_t* ab = aqs + (size_t) (bo + 2 * i) * dk::Q81_BYTES;
            const float d8 = sk::ld_h(ab);
            const int sc = (int) (int8_t) blk[192 + 8 * (m / 16) + (m % 16) / 4 + 4 * i];
            int dot = 0;
            for (int t = 0; t < 4; ++t) {
                const int v = 32 * (bo + 2 * i) + 4 * (m % 8) + t;   // block-relative
                dot += (sk::code_at(ty, blk, v) - 32) * (int) (int8_t) ab[4 + 4 * (m % 8) + t];
            }
            sumf += d8 * (float) (dot * sc);
        }
        return d * sumf;
    }
    // Q8_0: 8 values - row_dot's iqs = step * (k % ipb) with step = VDR_Q8_0 = 2, so call m reads the two words
    // 2m and 2m+1 (codes 8m..8m+7, weight block and activation block alike), one fp16 scale pair, (d_w * d_a) *
    // (float) sumi as vec_dot_q8_0_q8_1's
    int sumi = 0;
    for (int i = 0; i < 2; ++i)
        for (int t = 0; t < 4; ++t)
            sumi += (int) (int8_t) blk[2 + 8 * m + 4 * i + t] * (int) (int8_t) aqs[4 + 8 * m + 4 * i + t];
    const float dw = sk::ld_h(blk), da = sk::ld_h(aqs);
    return (dw * da) * (float) sumi;
}

/// The canonical row dot: row_dot's lane-strided calls (Fmt<TY>'s ipb a super-block / block, the calls in
/// ascending k) then warp_sum's butterfly (the levels at once, as the shuffles are), every lane's terms summed
/// in its own order.
float canon_row(int ty, const uint8_t* blk_row, const uint8_t* aqs_row, int rw) {
    const bool sup = sk::superblocked(ty);
    const int BB = sk::block_bytes(ty);
    const int ipb = ty == sk::TY_Q6_K ? 32 : (ty == sk::TY_Q8_0 ? 4 : 16);   // Fmt<TY>::ipb
    const int NB = sup ? rw / 256 : rw / 32;
    const int ncall = NB * ipb;
    const int xper = sup ? 8 : 1;   // q8_1 blocks per super-block (Fmt<TY>::qk / 32)
    float v[32];
    for (int lane = 0; lane < 32; ++lane) {
        float s = 0.0f;
        for (int k = lane; k < ncall; k += 32) {
            const int kbx = k / ipb, m = k % ipb;
            s += canon_call(ty, blk_row + (size_t) kbx * BB, aqs_row + (size_t) kbx * xper * dk::Q81_BYTES, m);
        }
        v[lane] = s;
    }
    for (int o = 16; o > 0; o >>= 1) {
        float w[32];
        for (int lane = 0; lane < 32; ++lane) w[lane] = v[lane] + v[lane ^ o];
        std::memcpy(v, w, sizeof(v));
    }
    return v[0];
}

/// The row's real sum S and the rounding bound T: the dequantized weights (dequant.hpp) against the dequantized
/// activations (d8 x code), in double.
void row_sums(int ty, const uint8_t* blk_row, const uint8_t* aqs_row, int rw, double& S, double& T) {
    const bool sup = sk::superblocked(ty);
    const int BB = sk::block_bytes(ty);
    const int NV = sup ? 256 : 32;
    const int NB = rw / NV;
    float wv[256];
    S = 0.0;
    T = 0.0;
    for (int b = 0; b < NB; ++b) {
        dequant_block(ty, blk_row + (size_t) b * BB, wv);
        for (int v = 0; v < NV; ++v) {
            const int vv = b * NV + v;
            const float d8 = sk::ld_h(aqs_row + (size_t) (vv / 32) * dk::Q81_BYTES);
            const float av = d8 * (float) (int8_t) aqs_row[(size_t) (vv / 32) * dk::Q81_BYTES + 4 + (vv % 32)];
            const double pr = (double) av * (double) wv[v];
            S += pr;
            T += std::fabs(pr);
        }
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20261214u);
    int nblk = 0, nrow = 0;
    double worst = 0.0;

    // (1) structure + (2) fragments over random blocks, every kind
    for (int t = 0; t < 4000; ++t) {
        for (int ki = 0; ki < NK; ++ki) {
            uint8_t blk[210];
            random_block(blk, kTy[ki], rng);
            check_structure(kTy[ki], blk);
            check_frags(kTy[ki], blk);
            ++nblk;
        }
    }

    // (3) exactness + (4) tolerance over full rows: the gate/up widths (n_embd 2048 / 2560), the Qwen4 down width
    // (n_ff 512) and the Flash-Next down width (640 - Q8_0 only, the K-quants need whole 256-value blocks)
    const int kRw[NK][5] = {{2048, 2560, 512, 0, 0}, {2048, 2560, 512, 0, 0}, {2048, 2560, 512, 0, 0},
                            {2048, 2560, 512, 640, 0}};
    for (int ki = 0; ki < NK; ++ki) {
        const int ty = kTy[ki];
        for (int r = 0; kRw[ki][r]; ++r) {
            const int rw = kRw[ki][r];
            const bool sup = sk::superblocked(ty);
            const int NB = sup ? rw / 256 : rw / 32;
            for (int t = 0; t < 100; ++t) {
                std::vector<uint8_t> blk_row((size_t) NB * sk::block_bytes(ty));
                for (int b = 0; b < NB; ++b) random_block(blk_row.data() + (size_t) b * sk::block_bytes(ty), ty, rng);
                const std::vector<uint8_t> aqs = random_row(rng, rw / 32);
                check_exactness(ty, blk_row.data(), aqs.data(), rw);
                const float m = mma_row(ty, blk_row.data(), aqs.data(), rw);
                const float c = canon_row(ty, blk_row.data(), aqs.data(), rw);
                double S, T;
                row_sums(ty, blk_row.data(), aqs.data(), rw, S, T);
                if (std::getenv("SM75_DBG"))
                    std::fprintf(stderr, "DBG %s rw %d iter %d: mma %.9g canon %.9g ref %.9g T %.9g\n", kName[ki], rw, t,
                                 m, c, S, T);
                const double bound = 1e-3 * T + 1e-9;
                if (std::fabs((double) m - (double) c) > bound) {
                    std::fprintf(stderr, "%s rw %d iter %d: mma %.9g canon %.9g (T %.9g)\n", kName[ki], rw, t, m, c, T);
                    fail("the mma path's row sum is away from the canonical walk past the bound");
                }
                const double rbound = 3e-4 * T + 1e-9;
                if (std::fabs((double) m - S) > rbound || std::fabs((double) c - S) > rbound) {
                    std::fprintf(stderr, "%s rw %d iter %d: mma %.9g canon %.9g ref %.9g (T %.9g)\n", kName[ki], rw, t, m,
                                 c, S, T);
                    fail("a row walk is away from the double reference past the bound");
                }
                if (T > 0) worst = std::max(worst, std::fabs((double) m - (double) c) / T);
                ++nrow;
            }
        }
    }

    std::printf("sm75_mma_test: OK (%d random blocks x %d kinds: structure + fragments + the integer bounds, "
                "%d full rows x 4 kinds x the widths: exactness + the mma/canonical/reference bounds; "
                "worst |mma - canon| / T = %.3g)\n",
                nblk, NK, nrow, worst);
    return 0;
}