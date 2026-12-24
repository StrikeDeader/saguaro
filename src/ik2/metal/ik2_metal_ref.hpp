// src/ik2/metal/ik2_metal_ref.hpp - the CPU reference of the ops the Metal engine (src/ik2/metal) runs on the GPU.
//
// Plain C++ (no Metal, no CUDA), the arithmetic of src/ik2/ik2_kernels.cu's kernels in F32, and the exact source the
// MSL kernels (src/ik2/metal/kernels/*.metal) mirror.  It is to the Metal engine what ik2_cpu.cpp's scalar rows and
// ref/inkling2.py are to the CUDA one: the thing the parity tests measure against (Linux CPU: tests/
// ik2_metal_ref_test.cpp; Mac GPU: src/ik2/metal/tests/ik2_metal_kernels_test.cpp, kernel against its reference).
// The value decodes follow decode_value (ik2_kernels.cu:2971) so the GGUF blocks read identically; NVFP4 row dots
// follow ik2_cpu.cpp's scalar rows (per-sub-block scale, the CPU lane's order) and the tests hold them to it.
//
// Layouts as the engine's: rows of tokens, a token's heads back to back, the K / V caches [slot][Hkv][D] FP16.
// This milestone: the GGUF types UD-Q4_K_XL holds (NVFP4, Q8_0) plus Q4_K / Q5_K / Q6_K for the dense weights of the
// other files; the IQ types and the Strata codecs join with their files.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ik2 {
namespace mref {

// the ggml type ids ik2's kernels use (ik2_kernels.cuh:641)
constexpr int kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14, kNVFP4 = 40;

inline float bits_to_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// FP16 bits -> F32 (every F16 pattern is exact in F32)
inline float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 0) {   // zero or subnormal: f = m * 2^-24
        const float v = (float) m * 5.9604644775390625e-8f;   // (exact: m <= 1023, 2^-24)
        return sign ? -v : v;
    }
    if (e == 0x1F) return bits_to_float(sign | 0x7F800000u | (m << 13));
    return bits_to_float(sign | ((e + 112) << 23) | (m << 13));
}
// F32 -> FP16 bits, round to nearest even, saturating nothing (CUDA __float2half_rn; the engine never feeds
// F16's range past +-65504 an expert / cache value does not already live in)
inline uint16_t f2h(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    uint32_t e = (u >> 23) & 0xFFu, m = u & 0x7FFFFFu;
    if (e == 0xFF) return (uint16_t) (sign | 0x7C00u | (m ? 0x200u : 0u));   // (inf / nan)
    int32_t x = (int32_t) e - 127 + 15;                                       // (the F16 exponent, biased)
    if (x >= 0x1F) return (uint16_t) (sign | 0x7C00u);                        // (overflow: inf)
    if (x <= 0) {                                                             // (subnormal F16 or zero)
        if (x < -10) return (uint16_t) sign;
        m |= 0x800000u;                          // (the implicit 1)
        const int sh = 14 - x;                   // (m >> sh keeps 10 mantissa bits + the sticky below)
        const uint32_t kept = m >> sh, low = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        return (uint16_t) (sign | (kept + (low > half || (low == half && (kept & 1)) ? 1u : 0u)));
    }
    const uint32_t kept = m >> 13, low = m & 0x1FFFu;
    uint32_t h = sign | ((uint32_t) x << 10) | (kept >> 0);
    if (low > 0x1000u || (low == 0x1000u && (kept & 1))) {
        h += 1u;                                 // (carry into the exponent is correct as-is)
    }
    return (uint16_t) h;
}

// the NVFP4 sub-block scale (ggml_ue4m3_to_fp32, the CUDA kernels' ue4m3 at ik2_kernels.cu:2891: an exponent bias of
// 8; 0x7F reads 0).  The codes of NVFP4 are the DOUBLED e2m1 values (0 1 2 3 4 6 8 12), so code x ue4m3 is exact.
inline float ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const int e = (x >> 3) & 0xF, m = x & 7;
    return e == 0 ? std::ldexp((float) m, -10) : std::ldexp(1.0f + (float) m / 8.0f, e - 8);
}

// one value of a block of `type` (decode_value's arithmetic, the types of this milestone)
inline float decode_value(int type, const uint8_t* blocks, size_t v) {
    if (type == kNVFP4) {   // 36 B / 64 values: four UE4M3 sub-block scales, then 8 bytes a 16-value sub-block
        static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        const uint8_t* b = blocks + (v / 64) * 36;
        const int i = (int) (v % 64), sb = i / 16, j = i % 16;
        const uint8_t byte = b[4 + sb * 8 + (j & 7)];
        return (float) kv[j < 8 ? (byte & 0xF) : (byte >> 4)] * ue4m3(b[sb]);
    }
    if (type == kQ8_0) {   // 34 B / 32 values: one F16 scale, 32 int8
        const uint8_t* b = blocks + (v / 32) * 34;
        return h2f((uint16_t) (b[0] | (b[1] << 8))) * (float) (int8_t) b[2 + v % 32];
    }
    if (type == kQ4_K) {   // 144 B / 256: F16 d / dmin + 6-bit sub-scales, 128 bytes of nibbles (Q5_K's low bits)
        const uint8_t* b = blocks + (v / 256) * 144;
        const int i = (int) (v % 256), j64 = i / 64, half = (i % 64) / 32, l = i % 32;
        const float d = h2f((uint16_t) (b[0] | (b[1] << 8)));
        const float mn = h2f((uint16_t) (b[2] | (b[3] << 8)));
        const uint8_t* q = b + 4;
        const int is = 2 * j64 + half;
        int sc, mm;
        if (is < 4) {
            sc = q[is] & 63, mm = q[is + 4] & 63;
        } else {
            sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4), mm = (q[is + 4] >> 4) | ((q[is] >> 6) << 4);
        }
        const uint8_t lo = b[16 + 32 * j64 + l];
        const int val = half ? (lo >> 4) : (lo & 0xF);
        return d * (float) sc * (float) val - mn * (float) mm;
    }
    if (type == kQ5_K) {   // 176 B / 256: as Q4_K plus a 32-byte row of high bits
        const uint8_t* b = blocks + (v / 256) * 176;
        const int i = (int) (v % 256), j64 = i / 64, half = (i % 64) / 32, l = i % 32;
        const float d = h2f((uint16_t) (b[0] | (b[1] << 8)));
        const float mn = h2f((uint16_t) (b[2] | (b[3] << 8)));
        const uint8_t* q = b + 4;
        const int is = 2 * j64 + half;
        int sc, mm;
        if (is < 4) {
            sc = q[is] & 63, mm = q[is + 4] & 63;
        } else {
            sc = (q[is + 4] & 0xF) | ((q[is - 4] >> 6) << 4), mm = (q[is + 4] >> 4) | ((q[is] >> 6) << 4);
        }
        const uint8_t lo = b[48 + 32 * j64 + l];
        const int hb = (b[16 + l] >> (2 * j64 + half)) & 1;
        const int val = (half ? (lo >> 4) : (lo & 0xF)) + (hb ? 16 : 0);
        return d * (float) sc * (float) val - mn * (float) mm;
    }
    if (type == kQ6_K) {   // 210 B / 256: ql / qh, 16 int8 sub-scales, an F16 d
        const uint8_t* b = blocks + (v / 256) * 210;
        const int i = (int) (v % 256), n = i / 128, lq = i % 128, qd = lq / 32, l = lq % 32;
        const uint8_t* ql = b + n * 64;
        const uint8_t* qh = b + 128 + n * 32;
        const int8_t* sc = (const int8_t*) b + 192 + n * 8;
        const float d = h2f((uint16_t) (b[208] | (b[209] << 8)));
        const uint8_t lo = ql[l + ((qd & 1) ? 32 : 0)];
        const int nib = qd >= 2 ? (lo >> 4) : (lo & 0xF);
        const int q = (int8_t) (nib | (((qh[l] >> (2 * qd)) & 3) << 4)) - 32;
        return d * (float) sc[l / 16 + 2 * qd] * (float) q;
    }
    return 0.0f;
}
// bytes of one row of `K` values of `type` (block_bytes * K / block_values)
inline size_t row_bytes(int type, int K) {
    if (type == kNVFP4) return (size_t) K * 36 / 64;
    if (type == kQ8_0) return (size_t) K * 34 / 32;
    if (type == kQ4_K) return (size_t) K * 144 / 256;
    if (type == kQ5_K) return (size_t) K * 176 / 256;
    if (type == kQ6_K) return (size_t) K * 210 / 256;
    return 0;
}

// one row of a matrix of blocks . x.  NVFP4 keeps the CPU lane's order (ik2_cpu.cpp's scalar rows: the 16-value
// sub-block's pair sums, the scale taken outside) so the dots agree with the lane to the bit.
inline float row_dot(int type, const uint8_t* w, const float* x, int K) {
    if (type == kNVFP4) {
        static const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        double acc = 0.0;
        for (int i = 0, nb = K / 64; i < nb; ++i) {
            const uint8_t* b = w + (size_t) i * 36;
            for (int sb = 0; sb < 4; ++sb) {
                float a = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t by = b[4 + sb * 8 + j];
                    a += kv[by & 0xF] * x[i * 64 + sb * 16 + j] + kv[by >> 4] * x[i * 64 + sb * 16 + j + 8];
                }
                acc += (double) ue4m3(b[sb]) * a;
            }
        }
        return (float) acc;
    }
    float a = 0.0f;
    for (int v = 0; v < K; ++v) a += decode_value(type, w, v) * x[v];
    return a;
}
inline float row_dot_f16(const uint16_t* w, const float* x, int K) {   // mv_f16_kernel's row
    float a = 0.0f;
    for (int v = 0; v < K; ++v) a += h2f(w[v]) * x[v];
    return a;
}
// y[N] = W[N][K] (blocks of `type`) . x  and  y[N] = W16[N][K] . x
inline void mv_blocks(int type, const uint8_t* W, int N, int K, const float* x, float* y) {
    const size_t rb = row_bytes(type, K);
    for (int r = 0; r < N; ++r) y[r] = row_dot(type, W + (size_t) r * rb, x, K);
}
inline void mv_f16(const uint16_t* W, int N, int K, const float* x, float* y) {
    for (int r = 0; r < N; ++r) y[r] = row_dot_f16(W + (size_t) r * K, x, K);
}

// y = x * rsqrt(mean(x^2) + eps) * w per row (w null: 1); rms and rms_multi / rms_impl's arithmetic
inline void rms(const float* x, const float* w, int rows, int D, float eps, float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t) r * D;
        float a = 0.0f;
        for (int d = 0; d < D; ++d) a += xr[d] * xr[d];
        const float rs = 1.0f / std::sqrt(a / (float) D + eps);
        float* yr = y + (size_t) r * D;
        for (int d = 0; d < D; ++d) yr[d] = xr[d] * rs * (w ? w[d] : 1.0f);
    }
}

// the scaled L2 clip of rows x G groups (l2clip_kernel): v = x * scale[g]; y = v * min(1, th / (|v| + 1e-6)) * tau,
// tau = 1 + alpha ln max(1, (pos[row] + 1) / n_floor) when pos is given (the full layers' log scaling)
inline void l2clip(const float* x, const float* scale, int rows, int G, int D, float th, const int* pos, float alpha,
                   float n_floor, float* y) {
    for (int row = 0; row < rows; ++row) {
        const float tau = pos ? 1.0f + alpha * std::log(std::fmax(1.0f, ((float) pos[row] + 1.0f) / n_floor)) : 1.0f;
        for (int g = 0; g < G; ++g) {
            const float* xr = x + ((size_t) row * G + g) * D;
            const float* sc = scale ? scale + (size_t) g * D : nullptr;
            float a = 0.0f;
            for (int d = 0; d < D; ++d) {
                const float v = xr[d] * (sc ? sc[d] : 1.0f);
                a += v * v;
            }
            float f = std::min(1.0f, th / (std::sqrt(a) + 1e-6f)) * tau;
            float* yr = y + ((size_t) row * G + g) * D;
            for (int d = 0; d < D; ++d) yr[d] = xr[d] * (sc ? sc[d] : 1.0f) * f;
        }
    }
}

// the folded short conv, T tokens (conv4_fused_kernel): xp = hist's 3 rows then x; y[t][c] = w[c] . xp[t..t+3]
// (+ dyn's lag taps, + residual); hist ends as xp's last 3 rows.  y must not alias x.
inline void conv4(const float* x, float* hist, const float* w, const float* dyn, int heads, int T, int C,
                  const float* residual, float* y) {
    for (int c = 0; c < C; ++c) {
        float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
        const float* wc = w + (size_t) c * 4;
        const float* dc_base = dyn ? dyn + (size_t) (c / (C / heads)) * 4 : nullptr;
        const int d_stride = heads * 4;
        for (int t = 0; t < T; ++t) {
            const size_t tc = (size_t) t * C + c;
            const float x_new = x[tc];
            float a = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x_new;
            if (dc_base) {
                const float* dc = dc_base + (size_t) t * d_stride;
                a += dc[0] * x_new + dc[1] * h2 + dc[2] * h1 + dc[3] * h0;
            }
            if (residual) a += residual[tc];
            y[tc] = a;
            h0 = h1;
            h1 = h2;
            h2 = x_new;
        }
        hist[c] = h0;
        hist[(size_t) C + c] = h1;
        hist[(size_t) 2 * C + c] = h2;
    }
}

// the attention residual (attn_res): the n states st[i] ([C] each) RMS-normed without a weight (res_eps),
// p = softmax_i(q . s_i / sqrt(C)) for each of the nq queries, out[nq][C] = sum_i p_i s_i_hat
inline void attn_res(const float* const* st, int n, const float* q, int nq, int C, float res_eps, float* out) {
    const float inv_sqrt_c = 1.0f / std::sqrt((float) C);
    std::vector<float> rs((size_t) n);
    for (int i = 0; i < n; ++i) {
        float ss = 0.0f;
        for (int c = 0; c < C; ++c) ss += st[i][c] * st[i][c];
        rs[i] = 1.0f / std::sqrt(ss / (float) C + res_eps);
    }
    for (int qi = 0; qi < nq; ++qi) {
        std::vector<float> sc((size_t) n);
        float m = -INFINITY;
        for (int i = 0; i < n; ++i) {
            float d = 0.0f;
            for (int c = 0; c < C; ++c) d += q[(size_t) qi * C + c] * st[i][c];
            sc[i] = d * rs[i] * inv_sqrt_c;
            m = std::fmax(m, sc[i]);
        }
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) sum += std::exp(sc[i] - m);
        float* orow = out + (size_t) qi * C;
        std::fill(orow, orow + C, 0.0f);
        for (int i = 0; i < n; ++i) {
            const float p = std::exp(sc[i] - m) / sum * rs[i];
            for (int c = 0; c < C; ++c) orow[c] += p * st[i][c];
        }
    }
}

// the relative bias of one token's heads (attn_probs_bias_f16's precompute): bias[h][d] = r[h] . proj[d]
inline void rel_bias(const float* r, const float* proj, int H, int d_rel, int extent, float* bias) {
    for (int h = 0; h < H; ++h)
        for (int d = 0; d < extent; ++d) {
            float a = 0.0f;
            for (int k = 0; k < d_rel; ++k) a += r[(size_t) h * d_rel + k] * proj[(size_t) d * d_rel + k];
            bias[(size_t) h * extent + d] = a;
        }
}

// one query's attention (attn_decode's arithmetic, the F16 cache, the relative bias precomputed, the sink in the
// softmax): query h at position qpos, keys j in [0, nk) at positions k0 + j (slot (k0 + j) % kv_cap, kv_cap 0:
// the keys sit at themselves), masked past the window, bias inside the extent.  out [H][D].
inline void attn_decode(const float* q, const float* bias, const float* sink, const uint16_t* kc, const uint16_t* vc,
                        int kv_cap, int H, int Hkv, int D, int k0, int nk, int qpos, float qk_scale, int extent,
                        int window, float* out) {
    for (int h = 0; h < H; ++h) {
        const int g = h / (H / Hkv);
        std::vector<float> lg((size_t) nk);
        float m = sink[h];   // (the sink logit is always in; its value is 0 - the caller passes the model's)
        for (int j = 0; j < nk; ++j) {
            const int kpos = k0 + j, dist = qpos - kpos;
            if (dist < 0 || dist >= window) {
                lg[j] = -INFINITY;
                continue;
            }
            const int slot = kv_cap > 0 ? kpos % kv_cap : kpos;
            const uint16_t* kr = kc + ((size_t) slot * Hkv + g) * D;
            float d = 0.0f;
            for (int i = 0; i < D; ++i) d += q[(size_t) h * D + i] * h2f(kr[i]);
            lg[j] = d * qk_scale + (dist < extent ? bias[(size_t) h * extent + dist] : 0.0f);
            m = std::fmax(m, lg[j]);
        }
        float den = std::exp(sink[h] - m);
        for (int j = 0; j < nk; ++j)
            if (lg[j] > -INFINITY) den += std::exp(lg[j] - m);
        const uint16_t* vb = vc;
        float* orow = out + (size_t) h * D;
        for (int i = 0; i < D; ++i) {
            float a = 0.0f;
            for (int j = 0; j < nk; ++j) {
                if (lg[j] <= -INFINITY) continue;
                const int kpos = k0 + j, slot = kv_cap > 0 ? kpos % kv_cap : kpos;
                a += std::exp(lg[j] - m) * h2f(vb[((size_t) slot * Hkv + g) * D + i]);
            }
            orow[i] = a / den;
        }
    }
}

// the attention's output gate: o *= sigmoid(g) (gate_mul)
inline void gate_mul(float* o, const float* g, size_t n) {
    for (size_t i = 0; i < n; ++i) o[i] *= 1.0f / (1.0f + std::exp(-g[i]));
}

// prep_qkv_r_f16_at for one token: q's and r's scaled-L2 clips in place (full layers: the log scaling's tau at
// pos), k's clip and v's norm written to the cache's slot as FP16, the sink logit sink_y[h] = sink_w[h] . x (given).
inline void prep_qkv_r(const float* x, float* q, const float* q_clip, const float* k_in, uint16_t* kc,
                       const float* v_in, uint16_t* vc, float* r, const float* r_clip, int pos, int H, int KV, int D,
                       int d_rel, float qk_clip, float rel_clip, float eps, bool log_scale, float alpha, float n_floor,
                       int kv_cap, const uint16_t* sink_w, int sink_k, float* sink_y) {
    const float tau = log_scale ? 1.0f + alpha * std::log(std::fmax(1.0f, ((float) pos + 1.0f) / n_floor)) : 1.0f;
    const int slot = kv_cap > 0 ? pos % kv_cap : pos;
    for (int h = 0; h < H; ++h) {
        const float* sc = q_clip ? q_clip + (size_t) h * D : nullptr;
        float* qr = q + (size_t) h * D;
        float a = 0.0f;
        for (int d = 0; d < D; ++d) {
            const float v = qr[d] * (sc ? sc[d] : 1.0f);
            a += v * v;
        }
        const float f = std::min(1.0f, qk_clip / (std::sqrt(a) + 1e-6f)) * tau;
        for (int d = 0; d < D; ++d) qr[d] = qr[d] * (sc ? sc[d] : 1.0f) * f;
        if (sink_w && sink_y) {
            float s = 0.0f;
            for (int j = 0; j < sink_k; ++j) s += h2f(sink_w[(size_t) h * sink_k + j]) * x[j];
            sink_y[h] = s;
        }
    }
    for (int h = 0; h < H; ++h) {
        const float* sc = r_clip ? r_clip + (size_t) h * d_rel : nullptr;
        float* rr = r + (size_t) h * d_rel;
        float a = 0.0f;
        for (int d = 0; d < d_rel; ++d) {
            const float v = rr[d] * (sc ? sc[d] : 1.0f);
            a += v * v;
        }
        const float f = std::min(1.0f, rel_clip / (std::sqrt(a) + 1e-6f)) * tau;
        for (int d = 0; d < d_rel; ++d) rr[d] = rr[d] * (sc ? sc[d] : 1.0f) * f;
    }
    for (int kv = 0; kv < KV; ++kv) {
        const float* kp = k_in + (size_t) kv * D;
        float a = 0.0f;
        for (int d = 0; d < D; ++d) a += kp[d] * kp[d];
        const float f = std::min(1.0f, qk_clip / (std::sqrt(a) + 1e-6f));
        uint16_t* kd = kc + ((size_t) slot * KV + kv) * D;
        for (int d = 0; d < D; ++d) kd[d] = f2h(kp[d] * f);
        const float* vp = v_in + (size_t) kv * D;
        a = 0.0f;
        for (int d = 0; d < D; ++d) a += vp[d] * vp[d];
        const float rs = 1.0f / std::sqrt(a / (float) D + eps);
        uint16_t* vd = vc + ((size_t) slot * KV + kv) * D;
        for (int d = 0; d < D; ++d) vd[d] = f2h(vp[d] * rs);
    }
}

// the router: sc = sigmoid(logits); the K largest of sc + bias (ties: the lower expert) -> top[K] ascending,
// w[K] = sc / (sum of the chosen + 1e-20) * scale
inline void route(const float* logits, const float* bias, int E, int K, float scale, int* top, float* w) {
    std::vector<float> v((size_t) E);
    for (int e = 0; e < E; ++e) v[e] = 1.0f / (1.0f + std::exp(-logits[e])) + bias[e];
    std::vector<char> taken((size_t) E, 0);
    for (int k = 0; k < K; ++k) {
        int best = -1;
        for (int e = 0; e < E; ++e)
            if (!taken[e] && (best < 0 || v[e] > v[best])) best = e;   // (strict > keeps the lower index on ties)
        taken[best] = 1;
        top[k] = best;
    }
    for (int a = 1; a < K; ++a) {   // ascending expert order (route_kernel's insertion sort)
        const int x = top[a];
        int b = a - 1;
        for (; b >= 0 && top[b] > x; --b) top[b + 1] = top[b];
        top[b + 1] = x;
    }
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += (w[k] = 1.0f / (1.0f + std::exp(-logits[top[k]])));
    for (int k = 0; k < K; ++k) w[k] = w[k] / (sum + 1e-20f) * scale;
}

// one slot's gate and up rows and the softcapped SwiGLU (experts_gate_up_swiglu + swiglu_cap_f32):
// g = (gate . x) sg, u = (up . x) su, h16[F] = gcap tanh(g/gcap) sigmoid(g) ucap tanh(u/ucap)
inline void experts_gate_up_swiglu(const uint8_t* gate, const uint8_t* up, int ty_gate, int ty_up, const float* x,
                                   int C, int F, float sg, float su, float gcap, float ucap, uint16_t* h) {
    for (int i = 0; i < F; ++i) {
        const float g = row_dot(ty_gate, gate + (size_t) i * row_bytes(ty_gate, C), x, C) * sg;
        const float u = row_dot(ty_up, up + (size_t) i * row_bytes(ty_up, C), x, C) * su;
        h[i] = f2h(gcap * std::tanh(g / gcap) * (1.0f / (1.0f + std::exp(-g))) * ucap * std::tanh(u / ucap));
    }
}
// one slot's down rows (experts_down): y[C] = down . h (h read as FP16, the sums F32)
inline void experts_down(const uint8_t* down, int ty_down, const uint16_t* h, int C, int F, float* y) {
    std::vector<float> hf((size_t) F);
    for (int i = 0; i < F; ++i) hf[i] = h2f(h[i]);
    for (int r = 0; r < C; ++r) y[r] = row_dot(ty_down, down + (size_t) r * row_bytes(ty_down, F), hf.data(), F);
}

// out[C] = conv(sum_k wt[k] y[inv[k] row]) + res (moe_combine_conv)
inline void moe_combine_conv(const float* y, const int* inv, const float* wt, int K, int C, float* hist,
                             const float* w, const float* res, float* out) {
    for (int c = 0; c < C; ++c) {
        float a = 0.0f;
        for (int k = 0; k < K; ++k) a += wt[k] * y[(size_t) inv[k] * C + c];
        const float h0 = hist[c], h1 = hist[(size_t) C + c], h2 = hist[(size_t) 2 * C + c];
        const float* wc = w + (size_t) c * 4;
        float b = wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * a;
        if (res) b += res[c];
        out[c] = b;
        hist[c] = h1;
        hist[(size_t) C + c] = h2;
        hist[(size_t) 2 * C + c] = a;
    }
}

// the loop's message gate for one token (loop_gate): g[r] = rx (D[r] . x) + rm (D[r + R] . m) with rx / rm the
// norms of x / m, y = (1 - tanh(F g)) x + tanh(G g) m; x and y may alias.
inline void loop_gate(const float* x, const float* m, const float* D, const float* F, const float* G, int C, int R,
                      float eps, float* g_scratch, float* y) {
    float sx = 0.0f, sm = 0.0f;
    for (int c = 0; c < C; ++c) sx += x[c] * x[c], sm += m[c] * m[c];
    const float rx = 1.0f / std::sqrt(sx / (float) C + eps), rm = 1.0f / std::sqrt(sm / (float) C + eps);
    for (int r = 0; r < R; ++r) {
        const float* dr = D + (size_t) r * 2 * C;
        float ax = 0.0f, am = 0.0f;
        for (int c = 0; c < C; ++c) ax += dr[c] * x[c], am += dr[C + c] * m[c];
        g_scratch[r] = rx * ax + rm * am;
    }
    for (int c = 0; c < C; ++c) {
        float f = 0.0f, gn = 0.0f;
        for (int r = 0; r < R; ++r) f += F[(size_t) r * C + c] * g_scratch[r], gn += G[(size_t) r * C + c] * g_scratch[r];
        y[c] = (1.0f - std::tanh(f)) * x[c] + std::tanh(gn) * m[c];
    }
}

inline void softcap(float* x, size_t n, float cap) {
    for (size_t i = 0; i < n; ++i) x[i] = cap * std::tanh(x[i] / cap);
}
inline void add(const float* a, const float* b, size_t n, float* y) {
    for (size_t i = 0; i < n; ++i) y[i] = a[i] + b[i];
}
inline void to_f16(const float* x, size_t n, uint16_t* y) {
    for (size_t i = 0; i < n; ++i) y[i] = f2h(x[i]);
}
// argmax over n (ties: the lower index)
inline int argmax(const float* x, int n) {
    int b = 0;
    for (int i = 1; i < n; ++i)
        if (x[i] > x[b]) b = i;
    return b;
}


// ---------------------------------------------------------------- the drafter (ik2_metal_draft.hpp; ik2_draft.cu's ops)

// NeoX rotary in place on x [rows][heads][128], row r at position pos0 + r, base theta
inline void rope_neox(float* x, int rows, int heads, int pos0, float theta) {
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h) {
            float* p = x + ((size_t) r * heads + h) * 128;
            for (int i = 0; i < 64; ++i) {
                const float inv = 1.0f / std::pow(theta, (float) (2 * i) / 128.0f);
                const float ang = (float) (pos0 + r) * inv, cs = std::cos(ang), sn = std::sin(ang);
                const float a = p[i], b = p[i + 64];
                p[i] = a * cs - b * sn, p[i + 64] = b * cs + a * sn;
            }
        }
}
inline void silu_mul(const float* g, const float* u, size_t n, float* y) {
    for (size_t i = 0; i < n; ++i) y[i] = g[i] / (1.0f + std::exp(-g[i])) * u[i];
}
// out [rows][C] = rms(sum_k alpha[k] x[k][row]) * w, the taps tap_stride floats apart
inline void mix_rms(const float* x, int n_tap, size_t tap_stride, int rows, int C, const float* alpha, const float* w,
                    float eps, float* out) {
    for (int r = 0; r < rows; ++r) {
        float* o = out + (size_t) r * C;
        double ss = 0;
        for (int c = 0; c < C; ++c) {
            float m = 0.0f;
            for (int t = 0; t < n_tap; ++t) m += alpha[t] * x[(size_t) t * tap_stride + (size_t) r * C + c];
            o[c] = m, ss += (double) m * m;
        }
        const float f = 1.0f / std::sqrt((float) (ss / C) + eps);
        for (int c = 0; c < C; ++c) o[c] *= f * w[c];
    }
}
// rows [n][row] into a ring of FP16 rows: row i at slot (pos0 + i) % cap
inline void store_f16(const float* src, int n, int row, int cap, int pos0, uint16_t* dst) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < row; ++j) dst[(size_t) ((pos0 + i) % cap) * row + j] = f2h(src[(size_t) i * row + j]);
}
// the drafter's attention: query qi of nq (q [nq][H][128]) over the context keys k_lo .. k_hi - 1 (slot pos % cap of
// kc / vc, FP16 [cap][Hkv][128]) and the block's own nq keys (kb / vb [nq][Hkv][128]); out [nq][H][128]
inline void draft_attn(const float* q, const uint16_t* kc, const uint16_t* vc, int cap, int k_lo, int k_hi,
                       const float* kb, const float* vb, int nq, int H, int Hkv, float scale, float* out) {
    const int KD = Hkv * 128, nc = k_hi - k_lo, nk = nc + nq;
    std::vector<float> lg((size_t) nk);
    for (int qi = 0; qi < nq; ++qi)
        for (int h = 0; h < H; ++h) {
            const int g = h / (H / Hkv);
            const float* qh = q + ((size_t) qi * H + h) * 128;
            float mx = -INFINITY;
            for (int j = 0; j < nk; ++j) {
                float a = 0.0f;
                for (int d = 0; d < 128; ++d)
                    a += qh[d] * (j < nc ? h2f(kc[(size_t) ((k_lo + j) % cap) * KD + g * 128 + d])
                                         : kb[(size_t) (j - nc) * KD + g * 128 + d]);
                lg[(size_t) j] = a * scale, mx = std::max(mx, lg[(size_t) j]);
            }
            double den = 0;
            for (int j = 0; j < nk; ++j) den += (lg[(size_t) j] = std::exp(lg[(size_t) j] - mx));
            float* o = out + ((size_t) qi * H + h) * 128;
            for (int d = 0; d < 128; ++d) {
                double a = 0;
                for (int j = 0; j < nk; ++j)
                    a += lg[(size_t) j] * (j < nc ? h2f(vc[(size_t) ((k_lo + j) % cap) * KD + g * 128 + d])
                                                  : vb[(size_t) (j - nc) * KD + g * 128 + d]);
                o[d] = (float) (a / den);
            }
        }
}
// the Markov head's input [state (R); w1[prev] (R, BF16); hidden (C); f (C)]
inline void rnn_inputs(const float* state, const uint16_t* w1, int prev, const float* hidden, const float* f, int R,
                       int C, float* out) {
    for (int i = 0; i < R; ++i) out[i] = state[i], out[R + i] = bits_to_float((uint32_t) w1[(size_t) prev * R + i] << 16);
    for (int i = 0; i < C; ++i) out[2 * R + i] = hidden[i], out[2 * R + C + i] = f[i];
}
// the GRU-like step: gate = sigmoid, cand = tanh, out = tanh; state = gate state + (1 - gate) cand, latent = out
inline void rnn_gates(const float* proj, const float* bias, int R, float* state, float* latent) {
    for (int i = 0; i < R; ++i) {
        const float gate = 1.0f / (1.0f + std::exp(-(proj[i] + bias[i])));
        state[i] = gate * state[i] + (1.0f - gate) * std::tanh(proj[R + i] + bias[R + i]);
        latent[i] = std::tanh(proj[2 * R + i] + bias[2 * R + i]);
    }
}
// a sampled token's noise (ik2_kernels.cuh's gumbel_noise): Gumbel(0, 1) of the salt, the position and the token
inline float gumbel_noise(uint64_t salt, int pos, int token) {
    uint64_t z = salt + 0x9E3779B97F4A7C15ull * ((uint64_t) (uint32_t) pos + 1ull) +
                 0xD6E8FEB86659FD93ull * ((uint64_t) (uint32_t) token + 1ull);
    z ^= z >> 30, z *= 0xBF58476D1CE4E5B9ull, z ^= z >> 27, z *= 0x94D049BB133111EBull, z ^= z >> 31;
    const float e = ((float) (uint32_t) (z >> 40) + 0.5f) * (1.0f / 16777216.0f);
    return -std::log(-std::log1p(-e));
}
// argmax over v < n of base[v] + bias[v] + sum_r Wq[r][v] (int8, ld) * x[r] * sc[r]; inv_t != 0: of
// cap tanh(that / cap) inv_t + gumbel_noise(salt, pos, v) (ties: the lower index)
inline int fold_argmax(const int8_t* Wq, int ld, const float* sc, const float* x, const float* base, const float* bias,
                       int R, int n, float inv_t = 0, float cap = 30, uint64_t salt = 0, int pos = 0) {
    std::vector<float> xs((size_t) R);
    for (int r = 0; r < R; ++r) xs[(size_t) r] = x[r] * sc[r];
    float best = -INFINITY;
    int bi = 0;
    for (int v = 0; v < n; ++v) {
        float d = 0.0f;
        for (int r = 0; r < R; ++r) d += (float) Wq[(size_t) r * ld + v] * xs[(size_t) r];
        float l = d + base[v] + bias[v];
        if (inv_t != 0.0f) l = cap * std::tanh(l / cap) * inv_t + gumbel_noise(salt, pos, v);
        if (l > best) best = l, bi = v;
    }
    return bi;
}

}  // namespace mref
}  // namespace ik2
