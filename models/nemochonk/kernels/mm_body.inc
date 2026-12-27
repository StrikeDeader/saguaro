// models/nemochonk/kernels/mm_body.inc - the matmul computation in ONE body, shared by the CPU backend
// (mm_cpu.cpp) and the CUDA/HIP kernels (mm.cu): every function here is portable C++, and the NC_DEVICE
// macro makes it a device function under nvcc / hipcc and a plain inline under g++.  A dot's op order
// is therefore the same on every backend; only the loop / launch structure around it is per backend.
//
// Included exactly once per translation unit, after mm.hpp.  Not a header on its own.
//
// The op order mirrors tools/nemochonk/ref.py's mm() (llama.cpp 3ea58b12's mul_mat on the CPU): the
// activations rounded per the weight's type, the weight dequantised exactly as stored, the dot
// accumulated in double and rounded to f32 once.  The conversions and the Q8_0 activation rounding
// live in quant_body.inc (bit-exact with ref/fixture.hpp and ggml).
//
// The K-quants (Q4_K / Q5_K / Q6_K) take ggml's exact-int path instead: the Q8_K activation
// quantizer and the generic eight-lane vec_dot row, transcribed op for op from the MoE library's
// moe.hpp (q8_K_quant / kquant_row_dot), which moe_ggml_test pins against ggml-cpu's own rows -
// bit-exact where that library's -march=native build does not fuse a mul into an add, within the
// test's stated fused-site bound where it does - so this body matches both (the plan's test) on
// every backend.

#include "quant_body.inc"

#include <cstddef>

namespace nemochonk::kernels {

// One weight element of row `p` (the row's base), element k: dequantised exactly as stored.
NC_DEVICE float mm_deq(const void* p, MmWeight w, size_t k) {
    if (w == MmWeight::F32) return ((const float*) p)[k];
    if (w == MmWeight::BF16) return nc_bf16_to_f32(((const uint16_t*) p)[k]);
    const uint8_t* blk = (const uint8_t*) p + (k / 32) * 34;
    uint16_t dh;
    std::memcpy(&dh, blk, 2);
    return (float) (int8_t) blk[2 + (k % 32)] * nc_f16_to_f32(dh);
}

// ggml-quants.c's nearest_int: the 1.5 * 2^23 add, ties to even - the rounding the Q8_K quantizer
// codes with.  Portable (the magic add's bits are the same on every backend), so the codes are the
// card's and the host's alike.  moe.hpp's nearest_int transcribed.
NC_DEVICE int nc_nearest_int(float f) {
    float v = f + 12582912.f;
    int i;
    std::memcpy(&i, &v, 4);
    return (i & 0x007fffff) - 0x00400000;
}

// ggml's get_scale_min_k4: the 6-bit scale and min of sub-block j (Q4_K / Q5_K's packed 12 scale
// bytes at the block's offset 4).  moe.hpp's kq_scale_min transcribed.
NC_DEVICE void nc_kq_scale_min(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// One f16 at p as the K-quant blocks store their d / dmin.  moe.hpp's f16_at transcribed.
NC_DEVICE float nc_f16_at(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return nc_f16_to_f32(h);
}

// One 256-value block of activations, ggml's quantize_row_q8_K_ref (the x86 quantize_row_q8_K calls
// it): the first largest |x| gives max, iscale = -127/max, code = min(127, nearest_int(iscale * x)),
// d = 1/iscale (f32); an all-zero block gets d 0 and zeroed codes.  One thread's serial order on
// every backend - moe.hpp's q8_K_quant per block, the order the device kernels stage with (no
// shuffle: the off-card test drives it one thread at a time and the values are the card's).
NC_DEVICE void nc_q8_K_block(const float* x, int8_t* codes, float* d) {
    float mx = 0, amax = 0;
    for (int j = 0; j < 256; ++j) {
        const float ax = fabsf(x[j]);
        if (ax > amax) {
            amax = ax;
            mx = x[j];
        }
    }
    if (!amax) {
        *d = 0;
        for (int j = 0; j < 256; ++j) codes[j] = 0;
        return;
    }
    const float iscale = -127.f / mx;
    for (int j = 0; j < 256; ++j) {
        const int v = nc_nearest_int(iscale * x[j]);
        codes[j] = (int8_t)(v < 127 ? v : 127);
    }
    *d = 1 / iscale;
}

// The row's Q8_K codes and scales, the blocks in order (the activation a Q4_K / Q5_K / Q6_K matmul
// sees; in a multiple of 256 - the contract).  moe.hpp's q8_K_quant transcribed.
NC_DEVICE void nc_q8_K_quant_row(const float* x, size_t in, int8_t* codes, float* d) {
    for (size_t b = 0; b < in / 256; ++b) nc_q8_K_block(x + b * 256, codes + b * 256, d + b);
}

// One 256-value block's Q8_K round trip - the quantizer's codes and scale dequantised back (the
// floats a Q8_K matmul's activation sees): moe.hpp's round_q8_K per block.
NC_DEVICE void nc_q8_K_round_block(const float* x, float* y) {
    int8_t codes[256];
    float d;
    nc_q8_K_block(x, codes, &d);
    for (int j = 0; j < 256; ++j) y[j] = d * (float)codes[j];
}

// One activation element as the matmul sees it: rounded per the weight's type (the NC BAR's
// gguf.q8_0_act for the quantised path).  The Q8_0 block's amax is recomputed per element - the
// block is 32 hot floats; hoisting it is a tuning step (N0.11), the values are the same.  The
// K-quants' Q8_K element is its 256-block's round trip; mm() routes K-quant weights to
// mm_kquant_row_dot and never calls this per element, the branch keeps the enum total.
NC_DEVICE float mm_act_at(const float* xrow, size_t k, MmAct act) {
    if (act == MmAct::None) return xrow[k];
    if (act == MmAct::BF16) return nc_round_bf16(xrow[k]);
    if (act == MmAct::Q8_K) {
        const size_t b = k / 256;
        int8_t codes[256];
        float d;
        nc_q8_K_block(xrow + b * 256, codes, &d);
        return d * (float)codes[k % 256];
    }
    const size_t b = k / 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xrow[b * 32 + j]));
    const float dh = nc_f16_to_f32(nc_f32_to_f16(amax / 127.0f));
    const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
    return dh != 0.0f ? std::nearbyint(xrow[k] * id) * dh : 0.0f;
}

// One output element: the dot of the W row and the activation row, double accumulate, f32 once.
NC_DEVICE float mm_dot(const void* Wrow, MmWeight w, const float* xrow, size_t in, MmAct act) {
    double acc = 0.0;
    for (size_t k = 0; k < in; ++k)
        acc += (double) mm_deq(Wrow, w, k) * (double) mm_act_at(xrow, k, act);
    return (float) acc;
}

// One output element of a K-quant row: ggml-cpu's generic vec_dot_q{4,5,6}_K_q8_K step for step -
// each 256-block's codes widened to int8 (the fifth bit / the 6-bit halves, Q6_K's -32 offset), the
// scale-weighted int products in eight int32 lanes, d * lane added into eight float lanes that run
// the whole row, the mins' term (Q4_K / Q5_K: dmin * the Q8_K bsums weighted by the 6-bit mins)
// subtracted from the row's sum a block at a time, and the lanes added in at the end.  moe.hpp's
// kquant_row_dot transcribed op for op (the same int lanes, the same f32 order - ggml-cpu's rows'
// order; bit-exact with them where their -march=native build does not fuse a mul into an add, within
// moe_ggml_test's stated bound where it does), over the Q8_K codes and scales nc_q8_K_quant_row's.  The
// lanes are why this is a whole-row function and not mm_dot's per-element shape.
NC_DEVICE float mm_kquant_row_dot(MmWeight w, const uint8_t* row, size_t in, const int8_t* ac, const float* ad) {
    float sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float sumf = 0;
    int8_t aux8[256];
    for (size_t i = 0; i < in / 256; ++i) {
        const int8_t* q8 = ac + 256 * i;
        int32_t aux32[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (w == MmWeight::Q6_K) {
            const uint8_t* blk = row + 210 * i;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            int8_t* a = aux8;
            for (int j = 0; j < 256; j += 128, a += 128, ql += 64, qh += 32)
                for (int l = 0; l < 32; ++l) {
                    a[l] = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    a[l + 32] = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    a[l + 64] = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    a[l + 96] = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                }
            const int8_t* sc = (const int8_t*)(blk + 192);
            const int8_t* aa = aux8;
            const int8_t* qq = q8;
            for (int j = 0; j < 16; ++j) {
                const int scale = sc[j];
                for (int h = 0; h < 2; ++h, qq += 8, aa += 8)
                    for (int l = 0; l < 8; ++l) aux32[l] += scale * (int16_t)(qq[l] * aa[l]);
            }
            const float d = nc_f16_at(blk + 208) * ad[i];
            for (int l = 0; l < 8; ++l) sums[l] += d * (float)aux32[l];
            continue;
        }
        const bool five = w == MmWeight::Q5_K;
        const uint8_t* blk = row + (five ? 176 : 144) * i;
        const uint8_t* q4 = blk + (five ? 48 : 16);
        const uint8_t* hm = blk + 16;
        int8_t* a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < 4; ++j, q4 += 32) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)((q4[l] & 0xF) + (five && (hm[l] & m) ? 16 : 0));
            a += 32;
            m = (uint8_t)(m << 1);
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)((q4[l] >> 4) + (five && (hm[l] & m) ? 16 : 0));
            a += 32;
            m = (uint8_t)(m << 1);
        }
        uint8_t scales[8], mins[8];
        for (int j = 0; j < 8; ++j) nc_kq_scale_min(j, blk + 4, scales + j, mins + j);
        int sumi = 0;
        for (int j = 0; j < 16; ++j) {
            int bs = 0;
            for (int l = 0; l < 16; ++l) bs += q8[16 * j + l];
            sumi += bs * mins[j / 2];
        }
        const int8_t* aa = aux8;
        const int8_t* qq = q8;
        for (int j = 0; j < 8; ++j) {
            const int32_t scale = scales[j];
            for (int h = 0; h < 4; ++h, qq += 8, aa += 8)
                for (int l = 0; l < 8; ++l) aux32[l] += scale * (int16_t)(qq[l] * aa[l]);
        }
        const float d = nc_f16_at(blk) * ad[i];
        for (int l = 0; l < 8; ++l) sums[l] += d * (float)aux32[l];
        const float dmin = nc_f16_at(blk + 2) * ad[i];
        sumf -= dmin * (float)sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    return sumf;
}

// The squared ReLU's per-element parts (ref.py's relu2_clamp, f32 ops in ggml's order):
// scale(tanh(x / limit), limit), relu, sqr.  limit is the family's pinned 16.
NC_DEVICE float mm_relu2_clamp_f(float x, float limit) {
    x = std::tanh(x * (1.0f / limit)) * limit;
    x = fmaxf(x, 0.0f);
    return x * x;
}

}  // namespace nemochonk::kernels