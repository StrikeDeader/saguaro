// models/nemochonk/kernels/dsa.hpp - NemoChonk's DSA (Mistral 5 Nano's sparse attention): the lightning indexer's
// scores, the top-2048 pick to 1M, and the int8 key / K/V stores.  PLAN-nemochonk N0.5.
//
// The math is tools/nemochonk/ref.py's dsa(), our transcription of llama.cpp 3ea58b12's graph and held to it at
// every seam by the tiny fixtures (models/nemochonk/tests/dsa_index_test.cpp): the query is LayerNorm(x) then
// projected (indexer.attn_q_b -> heads x dim), the key is projected then LayerNorm'd (indexer.attn_k,
// indexer.k_norm), the head weights are projected and scaled by 1 / sqrt(heads * dim); a key's score is
// sum_h relu(q_h . k) w_h over the causal positions and -inf past them.  A row with topk or fewer valid keys is
// dense - every position is a pick; above that the topk largest, ties by the lower index, written in position
// order, with the k-th minus the (k+1)-th largest as the near-tie margin.
//
// Two score paths, one contract.  score_f32 is the reference (the CPU lane, and what the goldens check).
// score_i8 is the card's: the keys int8 a row, the queries Q8_0 a 32-block the way ggml-cpu's SIMD quantizer
// rounds them.  Both live here so the device kernel and the CPU test run the same arithmetic - the tree's rule is
// that a kernel checked against another copy of itself proves nothing.  The int8 path's block sums are exact in
// int32; its f32 scaling may differ from the host's by an ulp where a compiler contracts a multiply, which every
// bar in this family (1e-5 f32, 1e-2 mx, the NC BAR's 1.5e-2) is far above.
//
// Library, not a runtime piece (N0): no allocation in the inline core, no device, no env knobs.  Every inline
// function below marked NEMOCHONK_HD is host and device code; select_picks (std::nth_element / std::sort) is
// host-only - the device pick is kernels/dsa.cu's topk_kernel.
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <cstdint>
#include <cstring>

// host and device under nvcc / hipcc, nothing in a plain C++ build
#if defined(__CUDACC__) || defined(__HIPCC__)
#define NEMOCHONK_HD __host__ __device__
#else
#define NEMOCHONK_HD
#endif

namespace nemochonk::dsa {

// ---- the geometry (PLAN-nemochonk section 3; PLAN-nemochonk-flash 4F row N0.5).  Every field is one of the
// file's own hparams - nothing here is a constant of a particular model: the named Configs below are the two
// shipped geometries, and a loaded file's own numbers reach the kernels through loader/layer_shapes.hpp's
// dsa_config() (F4).  Nano: 4 x 128, scale 1 / sqrt(512); Flash: 8 x 128, scale 1 / sqrt(1024).
struct Config {
    int heads = 4;      // nemochonk.attention.indexer.head_count
    int dim = 128;      // nemochonk.attention.indexer.key_length
    int topk = 2048;    // nemochonk.attention.indexer.top_k
    float eps = 1e-6f;  // nemochonk.attention.layer_norm_epsilon - the DSA norms' own epsilon

    // The head weights' scale, ref.py's dsa(): 1 / sqrt(heads * dim), computed - never a literal.  The caller
    // scales indexer.weights_proj's output by it once per row (ref.py multiplies iw by it before the scores).
    NEMOCHONK_HD inline float scale() const { return 1.0f / std::sqrt((float) (heads * dim)); }
};
inline constexpr Config kNano{4, 128, 2048, 1e-6f};
inline constexpr Config kFlash{8, 128, 2048, 1e-6f};

// The attention layer's own head (MQA: one K/V head) and the layers that carry a DSA.  Both are the file's
// hparams (attention.key_length, and the DSA mixer blocks' count); the named ones are Nano's - 256 over 9
// layers - and the Flash file's own numbers come from its metadata (13 DSA layers at 256: 12 trunk + the MTP).
inline constexpr int kAttnDimNano = 256;
inline constexpr int kAttnLayersNano = 9;
inline constexpr int kAttnDimFlash = 256;
inline constexpr int kAttnLayersFlash = 13;

// The activation block (Q8_0's, ggml's) and the K/V store's block (section 3's arithmetic: 256 = 2 x 128).
inline constexpr int kActBlock = 32;
inline constexpr int kKvBlock = 128;

// ---- f32 bit punning that compiles on the device too
NEMOCHONK_HD inline float bits_to_f32(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
NEMOCHONK_HD inline std::uint32_t f32_to_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// ---- LayerNorm, ggml_norm's order (ref.py layer_norm): the mean of a double sum held in f32, the variance from
// SSE 4-lane groups summed in double, then y * (1 / sqrt(var + eps)) * w + b, every step in f32.
NEMOCHONK_HD inline void layer_norm(const float* x, const float* w, const float* b, int n, float eps, float* y) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double) x[i];
    const float mean = (float) s / (float) n;
    const int n4 = n & ~3;
    double v = 0.0;
    for (int i = 0; i < n4; i += 4) {
        const float a0 = (x[i] - mean) * (x[i] - mean), a1 = (x[i + 1] - mean) * (x[i + 1] - mean);
        const float a2 = (x[i + 2] - mean) * (x[i + 2] - mean), a3 = (x[i + 3] - mean) * (x[i + 3] - mean);
        v += (double) ((a0 + a2) + (a1 + a3));
    }
    for (int i = n4; i < n; ++i) {
        const float a = (x[i] - mean) * (x[i] - mean);
        v += (double) a;
    }
    const float var = (float) (v / (double) n);
    const float inv = 1.0f / std::sqrt(var + eps);
    for (int i = 0; i < n; ++i) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

// ---- f16, for the Q8_0 activation scale ggml holds at f16's precision (the stores' own scales stay f32):
// f32 to f16's bits (round to nearest even) and back to the f32 that value has.
NEMOCHONK_HD inline std::uint32_t f32_to_f16_bits(float f) {
    const std::uint32_t u = f32_to_bits(f);
    const std::uint32_t s = (u >> 16) & 0x8000;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    std::uint32_t m = u & 0x7fffff;
    if (((u >> 23) & 0xff) == 0xff) return s | 0x7c00 | (m ? 0x200 : 0);
    if (e >= 31) return s | 0x7c00;
    if (e <= 0) {
        if (e < -10) return s;
        m |= 0x800000;
        const std::uint32_t sh = (std::uint32_t) (14 - e), rem = m & ((1u << sh) - 1);
        std::uint32_t hm = m >> sh;
        const std::uint32_t half = 1u << (sh - 1);
        if (rem > half || (rem == half && (hm & 1))) ++hm;
        return s | hm;
    }
    std::uint32_t hm = m >> 13;
    const std::uint32_t rem = m & 0x1fff;
    std::uint32_t out = s | ((std::uint32_t) e << 10) | hm;
    if (rem > 0x1000 || (rem == 0x1000 && (hm & 1))) ++out;
    return out;
}
NEMOCHONK_HD inline float f16_bits_to_f32(std::uint32_t h) {
    const std::uint32_t s = (h & 0x8000) << 16;
    unsigned e = (h >> 10) & 0x1f;
    std::uint32_t m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) return bits_to_f32(s);
        e = 127 - 15 + 1;
        while (!(m & 0x400)) {
            m <<= 1;
            --e;
        }
        u = s | (e << 23) | ((m & 0x3ff) << 13);
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    return bits_to_f32(u);
}
NEMOCHONK_HD inline float f16_round(float f) { return f16_bits_to_f32(f32_to_f16_bits(f)); }

// ---- the Q8_0 activation rounding, ggml-cpu's SIMD quantizer (id = 127 / amax, ties to even, the block's scale
// held at f16's precision; a zero block stays zero).  quant writes the codes and the scales, dequant the values
// back; n is a multiple of kActBlock.
NEMOCHONK_HD inline void quant_act_q8(const float* x, int n, std::int8_t* code, float* scale) {
    for (int b = 0; b < n; b += kActBlock) {
        float amax = 0.0f;
        for (int j = 0; j < kActBlock; ++j) amax = std::fmax(amax, std::fabs(x[b + j]));
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        scale[b / kActBlock] = amax != 0.0f ? f16_round(amax / 127.0f) : 0.0f;
        for (int j = 0; j < kActBlock; ++j) code[b + j] = (std::int8_t) std::nearbyint(x[b + j] * id);
    }
}
NEMOCHONK_HD inline void dequant_act_q8(const std::int8_t* code, const float* scale, int n, float* x) {
    for (int b = 0; b < n; b += kActBlock)
        for (int j = 0; j < kActBlock; ++j) x[b + j] = (float) code[b + j] * scale[b / kActBlock];
}

// ---- the indexer's key store: one key per row, dim int8 codes and one f32 scale over the row (section 3's
// "128 int8 + scale" = 132 B a key a layer).  The scale is amax / 127 and the code the value over 127 / amax
// rounded to nearest even, so a key's worst error is half an LSB of its own amax.
NEMOCHONK_HD inline int key_bytes(int dim) { return dim + (int) sizeof(float); }
NEMOCHONK_HD inline void quant_key(const float* k, int dim, std::int8_t* q, float* scale) {
    float amax = 0.0f;
    for (int i = 0; i < dim; ++i) amax = std::fmax(amax, std::fabs(k[i]));
    *scale = amax != 0.0f ? amax / 127.0f : 0.0f;
    const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
    for (int i = 0; i < dim; ++i) q[i] = (std::int8_t) std::nearbyint(k[i] * id);
}
NEMOCHONK_HD inline void dequant_key(const std::int8_t* q, float scale, int dim, float* k) {
    for (int i = 0; i < dim; ++i) k[i] = (float) q[i] * scale;
}

// ---- the attention layer's K/V store: K and V of head_dim, kKvBlock a block, one f32 scale a block (section 3's
// "K 256 + V 256 + scales" = 528 B a token a layer at head_dim 256).
NEMOCHONK_HD inline int kv_blocks(int dim) { return (dim + kKvBlock - 1) / kKvBlock; }
NEMOCHONK_HD inline int kv_bytes(int dim) { return 2 * dim + 2 * kv_blocks(dim) * (int) sizeof(float); }
NEMOCHONK_HD inline void quant_kv(const float* src, int dim, std::int8_t* q, float* scale) {
    for (int b = 0; b < dim; b += kKvBlock) {
        const int n = dim - b < kKvBlock ? dim - b : kKvBlock;  // std::min, device-safe
        float amax = 0.0f;
        for (int j = 0; j < n; ++j) amax = std::fmax(amax, std::fabs(src[b + j]));
        scale[b / kKvBlock] = amax != 0.0f ? amax / 127.0f : 0.0f;
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        for (int j = 0; j < n; ++j) q[b + j] = (std::int8_t) std::nearbyint(src[b + j] * id);
    }
}
NEMOCHONK_HD inline void dequant_kv(const std::int8_t* q, const float* scale, int dim, float* dst) {
    for (int b = 0; b < dim; b += kKvBlock) {
        const int n = dim - b < kKvBlock ? dim - b : kKvBlock;  // std::min, device-safe
        for (int j = 0; j < n; ++j) dst[b + j] = (float) q[b + j] * scale[b / kKvBlock];
    }
}

// ---- the scores.  q is one row's queries (heads x dim), w its head weights, k one key.
// The f32 path: each head's dot and the weighted sum in f64 (ref.py's order), the heads in order, the result f32.
NEMOCHONK_HD inline float score_f32(const float* q, const float* k, const float* w, int heads, int dim) {
    double acc = 0.0;
    for (int h = 0; h < heads; ++h) {
        double dot = 0.0;
        for (int e = 0; e < dim; ++e) dot += (double) q[(size_t) h * dim + e] * (double) k[e];
        acc += std::fmax(dot, 0.0) * (double) w[h];
    }
    return (float) acc;
}

// The int8 path: the query's Q8_0 blocks (code and scale, kActBlock a block, heads x dim values, the scales
// heads x dim / kActBlock) against one key's codes and scale.  Each block's product sum is exact in int32; the
// blocks and the heads are then scaled and summed in f32, in block and head order.
NEMOCHONK_HD inline float score_i8(const std::int8_t* qc, const float* qs, const std::int8_t* kc, float ks,
                                   const float* w, int heads, int dim) {
    const int blocks = dim / kActBlock;
    float acc = 0.0f;
    for (int h = 0; h < heads; ++h) {
        float dot = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            int sum = 0;
            const std::int8_t* q = qc + (size_t) h * dim + b * kActBlock;
            const std::int8_t* k = kc + b * kActBlock;
            for (int j = 0; j < kActBlock; ++j) sum += (int) q[j] * (int) k[j];
            dot += qs[(size_t) h * blocks + b] * (float) sum;
        }
        acc += std::fmax(dot, 0.0f) * ks * w[h];
    }
    return acc;
}

// ---- the picks of one row: the topk largest of score[0, n) - n is the row's valid (causal) count - ties by the
// lower index, written to out in position order (the whole row ascending, so a pick seam compares element for
// element and the attention gathers its rows in order); margin is the k-th minus the (k+1)-th largest, or +inf
// when n <= topk, where every position is a pick (the dense path).  scratch is n floats.  Returns the count
// written.
inline int select_picks(const float* score, int n, int topk, int* out, float* margin, float* scratch) {
    if (n <= 0) {
        *margin = HUGE_VALF;
        return 0;
    }
    if (n <= topk) {
        for (int i = 0; i < n; ++i) out[i] = i;
        *margin = HUGE_VALF;
        return n;
    }
    std::memcpy(scratch, score, (size_t) n * sizeof(float));
    std::nth_element(scratch, scratch + (topk - 1), scratch + n, std::greater<float>());
    const float thr = scratch[topk - 1];
    float nxt = -HUGE_VALF;
    for (int i = topk; i < n; ++i) nxt = std::fmax(nxt, scratch[i]);
    *margin = thr - nxt;
    int w = 0;
    for (int i = 0; i < n && w < topk; ++i)
        if (score[i] > thr) out[w++] = i;
    for (int i = 0; i < n && w < topk; ++i)
        if (score[i] == thr) out[w++] = i;
    std::sort(out, out + w);
    return w;
}

// ---- the host side (kernels/dsa.cpp): the score matrix over a chunk's rows, the picks, and the seam rule.
// Row t of the matrix sees n0 + t + 1 positions (the n0 cached keys plus its own); the rest is -inf.  The int8
// path quantizes each row's queries with quant_act_q8 on the way in, so the store holds only the keys.
void index_scores_f32(const float* iq, const float* ik, const float* iw, int n0, int T, int n, int heads, int dim,
                      float* out);
void index_scores_i8(const float* iq, const std::int8_t* ik_code, const float* ik_scale, const float* iw, int n0,
                     int T, int n, int heads, int dim, float* out);

// Row t's picks (n0 + t + 1 positions, the rest of its row -1) and its margin; the score rows are score_stride
// apart, scratch one row's worth of floats.  Returns the largest count written.
int index_picks(const float* score, long long score_stride, int n0, int T, int topk, float* scratch, int* out,
                float* margin);

// The pick-seam rule (PLAN-nc-n0-5's NC BAR): the flips between two rows of picks and how many of them the two
// score sets do NOT explain.  Unexplained flips must be 0.
struct PickSeam {
    int flips = 0, bad = 0;
};
PickSeam pick_flips(const int* own, const int* want, int rows, int topk, const float* s_own, const float* s_want,
                    long long score_stride, const int* valid);

}  // namespace nemochonk::dsa