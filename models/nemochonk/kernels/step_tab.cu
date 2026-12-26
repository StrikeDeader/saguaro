// models/nemochonk/kernels/step_tab.cu - see step_tab.hpp.
#include "nemochonk/kernels/step_tab.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace nemochonk::kernels::step {
#if defined(__HIPCC__)
bool supported(const GdpShapes&, int, int, int, int) { return false; }
void gdp_prep(const GdpRow*, const float*, const float*, float*, float*, float*, float*, const float*, const float*,
              const float*, float*, const GdpShapes&, int, int, float, bool, std::int64_t, void*) {}
void gdp_scan(const GdpRow*, const float*, const float*, const float*, const float*, const float*, float*,
              const GdpShapes&, int, int, std::int64_t, void*) {}
void attn_store(const AttnRow*, const float*, const float*, const float*, float, const float*, const float*, int, int,
                void*) {}
void attn_picks(const AttnRow*, const float*, const float*, float, int, int, int, float*, std::int64_t, int*, float*,
                void*) {}
void attn(const AttnRow*, const float*, const int*, int, int, int, int, float, float*, float*, void*) {}
}  // namespace nemochonk::kernels::step
#else
}  // namespace nemochonk::kernels::step

#include "nemochonk/kernels/attn_tc.cuh"
#include "nemochonk/kernels/gdp_body.inc"
#include "nemochonk/kernels/topk_body.cuh"

namespace nemochonk::kernels::step {
namespace {

constexpr int kD = 128, kTaps = 4;

__device__ __forceinline__ float wsum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__device__ __forceinline__ float wmax(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

struct PrepArgs {
    const GdpRow* tab;
    const float *qkv, *kW, *alpha, *dt_bias, *a_log;
    float *q, *k, *v, *beta, *gg;
    int h, vd, r, w, C, units;
    float lo;
    int has_floor;
    std::int64_t slot;
};
// a warp a unit of 128 channels: a head's q row, a copy's k row, or 128 of the v channels; the last block the gates
__global__ void __launch_bounds__(128) prep_kernel(const PrepArgs a) {
    const int row = blockIdx.y, lane = threadIdx.x & 31, u = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (u >= a.units) {
        if ((int) blockIdx.x * 4 < a.units) return;   // (the padding warps of the last unit block)
        const int rh = a.r * a.h, i0 = threadIdx.x;
        for (int j = 0; j < a.w; ++j) {
            const int tok = row * a.w + j;
            for (int i = i0; i < rh; i += blockDim.x) a.beta[tok * rh + i] = gdp_sigmoid_f(a.beta[tok * rh + i]);
            for (int i = i0; i < a.h; i += blockDim.x) {
                float g = gdp_softplus_f(a.alpha[tok * a.h + i] + a.dt_bias[i]) * a.a_log[i];
                if (a.has_floor) g = fminf(fmaxf(g, a.lo), 0.0f);
                a.gg[tok * a.h + i] = g;
            }
        }
        return;
    }
    const GdpRow t = a.tab[row];
    const int hd = a.h * kD, rhd = a.r * hd, rhv = a.r * a.h * a.vd, c0 = u * kD + lane;
    const std::int64_t ge = (std::int64_t) a.h * a.vd * kD;
    float st[kTaps - 1][4], wt[kTaps][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int c = c0 + 32 * n;
        const float4 cw = *reinterpret_cast<const float4*>(a.kW + (size_t) c * kTaps);
        wt[0][n] = cw.x, wt[1][n] = cw.y, wt[2][n] = cw.z, wt[3][n] = cw.w;
#pragma unroll
        for (int i = 0; i < kTaps - 1; ++i) st[i][n] = t.conv_src[(size_t) i * a.C + c];
    }
    auto keep = [&](float* to) {
#pragma unroll
        for (int i = 0; i < kTaps - 1; ++i)
#pragma unroll
            for (int n = 0; n < 4; ++n) to[(size_t) i * a.C + c0 + 32 * n] = st[i][n];
    };
    if (t.win) keep(t.win + ge);
    for (int j = 0; j < a.w; ++j) {
        const size_t tok = (size_t) row * a.w + j;
        const float* x = a.qkv + tok * a.C + c0;
        float y[4], s = 0.0f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float xn = x[32 * n];
            y[n] = gdp_silu_f(st[0][n] * wt[0][n] + st[1][n] * wt[1][n] + st[2][n] * wt[2][n] + xn * wt[3][n]);
            st[0][n] = st[1][n], st[1][n] = st[2][n], st[2][n] = xn;
            s += y[n] * y[n];
        }
        if (t.win) keep(t.win + (j + 1) * a.slot + ge);
        float* to;
        if (c0 < hd + rhd) {
            const float f = 1.0f / sqrtf(wsum(s) + 1e-6f);
#pragma unroll
            for (int n = 0; n < 4; ++n) y[n] *= f;
            to = c0 < hd ? a.q + tok * hd + c0 : a.k + tok * rhd + (c0 - hd);
        } else {
            to = a.v + tok * rhv + (c0 - hd - rhd);
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) to[32 * n] = y[n];
    }
    keep(t.conv);
}

struct ScanArgs {
    const GdpRow* tab;
    const float *q, *k, *v, *decay, *beta;
    float* o;
    int h, vd, r, w;
    float iq;
    std::int64_t slot;
};
// gdp_scan.cu's column scan: a warp a state column, 8 columns a block
__global__ void __launch_bounds__(256) scan_kernel(const ScanArgs a) {
    constexpr int N = kD / 32;
    const int lane = threadIdx.x & 31, j = (int) blockIdx.y * 8 + (threadIdx.x >> 5);
    if (j >= a.vd) return;
    const int row = blockIdx.x / a.h, hh = blockIdx.x % a.h, hd = a.h * kD, hv = a.h * a.vd;
    const GdpRow tr = a.tab[row];
    const int at = hh * a.vd + j;
    float s[N];
#pragma unroll
    for (int n = 0; n < N; ++n) s[n] = tr.src[at + (size_t) (lane + 32 * n) * hv];
    if (tr.win)
#pragma unroll
        for (int n = 0; n < N; ++n) tr.win[at + (size_t) (lane + 32 * n) * hv] = s[n];
    for (int t = 0; t < a.w; ++t) {
        const size_t tok = (size_t) row * a.w + t;
        const float dec = expf(a.decay[tok * a.h + hh]);
#pragma unroll
        for (int n = 0; n < N; ++n) s[n] *= dec;
        for (int u = 0; u < a.r; ++u) {
            const float* kp = a.k + (tok * a.r + u) * hd + hh * kD + lane;
            float kv[N], sk = 0.0f;
#pragma unroll
            for (int n = 0; n < N; ++n) kv[n] = kp[32 * n];
#pragma unroll
            for (int n = 0; n < N; ++n) sk += s[n] * kv[n];
            sk = wsum(sk);
            const float dlt = (a.v[(tok * a.r + u) * hv + at] - sk) * a.beta[(tok * a.r + u) * a.h + hh];
#pragma unroll
            for (int n = 0; n < N; ++n) s[n] += kv[n] * dlt;
        }
        if (tr.win) {
            float* ws = tr.win + (std::int64_t) (t + 1) * a.slot + at;
#pragma unroll
            for (int n = 0; n < N; ++n) ws[(size_t) (lane + 32 * n) * hv] = s[n];
        }
        const float* qp = a.q + tok * hd + hh * kD + lane;
        float dot = 0.0f;
#pragma unroll
        for (int n = 0; n < N; ++n) dot += s[n] * qp[32 * n];
        dot = wsum(dot);
        if (lane == 0) a.o[tok * hv + at] = dot * a.iq;
    }
#pragma unroll
    for (int n = 0; n < N; ++n) tr.state[at + (size_t) (lane + 32 * n) * hv] = s[n];
}

// a block a token: thread i the i-th channel of the key and of K's and V's two 128-channel blocks
__global__ void __launch_bounds__(128) store_kernel(const AttnRow* tab, const float* ik0, const float* kn_w,
                                                    const float* kn_b, float eps, const float* kk, const float* vv, int w) {
    __shared__ float red[4][5];
    const int tok = blockIdx.x, i = threadIdx.x, warp = i >> 5, lane = i & 31;
    const AttnRow r = tab[tok / w];
    const std::int64_t pos = (std::int64_t) r.n0 + tok % w;
    float x = ik0[(size_t) tok * 128 + i];
    auto sum4 = [&](float v, int c) {
        v = wsum(v);
        if (lane == 0) red[warp][c] = v;
        __syncthreads();
        return red[0][c] + red[1][c] + red[2][c] + red[3][c];
    };
    const float mean = sum4(x, 0) / 128.0f;
    x -= mean;
    const float var = sum4(x * x, 1) / 128.0f;
    x = x * (1.0f / sqrtf(var + eps)) * kn_w[i] + kn_b[i];
    float y[5] = {x, kk[(size_t) tok * 256 + i], kk[(size_t) tok * 256 + 128 + i], vv[(size_t) tok * 256 + i],
                  vv[(size_t) tok * 256 + 128 + i]};
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 5; ++c) {
        const float m = wmax(fabsf(y[c]));
        if (lane == 0) red[warp][c] = m;
    }
    __syncthreads();
    std::int8_t* kv = r.kv + pos * 528;
#pragma unroll
    for (int c = 0; c < 5; ++c) {
        const float m = fmaxf(fmaxf(red[0][c], red[1][c]), fmaxf(red[2][c], red[3][c]));
        const std::int8_t q = (std::int8_t) rintf(y[c] * (m != 0.0f ? 127.0f / m : 0.0f));
        if (c == 0) r.keys[pos * 128 + i] = q;
        else kv[(c - 1) * 128 + i] = q;
        if (i == 0) {
            if (c == 0) r.scales[pos] = m / 127.0f;
            else reinterpret_cast<float*>(kv + 512)[c - 1] = m / 127.0f;
        }
    }
}

constexpr int kScoreBlocks = 32;   // the ranges of a conversation's keys
__global__ void __launch_bounds__(256) score_kernel(const AttnRow* tab, const float* iq, const float* iw, float sc, int w,
                                                    int topk, float* out, std::int64_t stride) {
    extern __shared__ __align__(16) int qc[];   // a token's 128 words of codes, then its 16 block scales
    const int row = blockIdx.y, i = threadIdx.x;
    const AttnRow r = tab[row];
    const std::int64_t n = (std::int64_t) r.n0 + w;
    if (n <= topk) return;
    float* qs = reinterpret_cast<float*>(qc + w * 128);
    for (int b = i; b < w * 16; b += blockDim.x) {
        const float* p = iq + (size_t) row * w * 512 + b * 32;
        float m = 0.0f;
        for (int j = 0; j < 32; ++j) m = fmaxf(m, fabsf(p[j]));
        const float id = m != 0.0f ? 127.0f / m : 0.0f;
        qs[b] = m != 0.0f ? dsa::f16_round(m / 127.0f) : 0.0f;
        for (int j = 0; j < 8; ++j) {
            unsigned v = 0;
            for (int e = 0; e < 4; ++e) v |= ((unsigned) __float2int_rn(p[4 * j + e] * id) & 255u) << (8 * e);
            qc[b * 8 + j] = (int) v;
        }
    }
    __syncthreads();
    const std::int64_t lo = n * blockIdx.x / kScoreBlocks, hi = n * (blockIdx.x + 1) / kScoreBlocks;
    for (std::int64_t s = lo + i; s < hi; s += blockDim.x) {
        int4 k[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = reinterpret_cast<const int4*>(r.keys + s * 128)[j];
        const float ks = r.scales[s] * sc;
        for (int j = 0; j < w; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = 0.0f;
                const int4* q = reinterpret_cast<const int4*>(qc + j * 128 + h * 32);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int4 q0 = q[2 * b], q1 = q[2 * b + 1], k0 = k[2 * b], k1 = k[2 * b + 1];
                    int d = __dp4a(q0.x, k0.x, 0);
                    d = __dp4a(q0.y, k0.y, d), d = __dp4a(q0.z, k0.z, d), d = __dp4a(q0.w, k0.w, d);
                    d = __dp4a(q1.x, k1.x, d), d = __dp4a(q1.y, k1.y, d), d = __dp4a(q1.z, k1.z, d), d = __dp4a(q1.w, k1.w, d);
                    dot += qs[j * 16 + h * 4 + b] * (float) d;
                }
                acc += fmaxf(dot, 0.0f) * iw[((size_t) row * w + j) * 4 + h];
            }
            out[((size_t) row * w + j) * stride + s] = s <= r.n0 + j ? acc * ks : -HUGE_VALF;
        }
    }
}
__global__ void pick_kernel(const AttnRow* tab, int w, int topk, const float* score, std::int64_t stride, int* picks,
                            float* margin) {
    const int tok = blockIdx.x, n = tab[tok / w].n0 + tok % w + 1;
    if (n > topk) dsa::topk_row(score + (size_t) tok * stride, n, topk, picks + (size_t) tok * topk, margin + tok);
}

__global__ void __launch_bounds__(128, 3) split_kernel(const AttnRow* tab, const float* q, const int* picks, int w, int topk,
                                                       int heads, float scl2, float* parts) {
    extern __shared__ __align__(16) unsigned char raw[];
    AttnShared& S = *reinterpret_cast<AttnShared*>(raw);
    const int tok = blockIdx.x, hg = blockIdx.y, sp = blockIdx.z;
    const AttnRow r = tab[tok / w];
    const int n0 = r.n0 + tok % w + 1, n = min(n0, topk), ch = (n + kCell - 1) / kCell;
    float acc[8][4];
    attn_body(S, q + ((size_t) tok * heads + hg * 16) * 256, r.kv, 528, reinterpret_cast<const float*>(r.kv + 512), 132,
              n0 > topk ? picks + (size_t) tok * topk : nullptr, n, ch * sp / kSplits * kCell, ch * (sp + 1) / kSplits * kCell,
              scl2, acc);
    __syncthreads();
    float* to = parts + (((size_t) tok * kSplits + sp) * heads + hg * 16) * 258;
    if (threadIdx.x < 16) to[4096 + 2 * threadIdx.x] = S.mrow[threadIdx.x], to[4096 + 2 * threadIdx.x + 1] = S.lsum[threadIdx.x];
    attn_put(acc, to, [](int) { return 1.0f; });
}
__global__ void __launch_bounds__(256) merge_kernel(const float* parts, int heads, float* out) {
    const int tok = blockIdx.x / heads, h = blockIdx.x % heads, d = threadIdx.x;
    const float* p = parts + (size_t) tok * kSplits * heads * 258 + (h >> 4) * 16 * 258;
    const size_t step = (size_t) heads * 258;
    const int g = h & 15;
    float m[kSplits], M = -INFINITY, L = 0.0f, O = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) m[s] = p[s * step + 4096 + 2 * g], M = fmaxf(M, m[s]);
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
        const float f = m[s] == -INFINITY ? 0.0f : exp2f(m[s] - M);
        L += p[s * step + 4096 + 2 * g + 1] * f, O += p[s * step + g * 256 + d] * f;
    }
    out[(size_t) blockIdx.x * 256 + d] = O / L;
}

}  // namespace

bool supported(const GdpShapes& s, int heads, int head_dim, int ih, int idim) {
    return s.d == kD && s.conv == kTaps && (s.r * s.h * s.v) % kD == 0 && s.v % 8 == 0 && heads > 0 && heads % 16 == 0 &&
           head_dim == 256 && ih == 4 && idim == 128 && dsa::kKvBlock == 128 && tensor_cores();
}

void gdp_prep(const GdpRow* tab, const float* qkv, const float* conv_w, float* q, float* k, float* v, float* beta,
              const float* alpha, const float* dt_bias, const float* a_log, float* gg, const GdpShapes& s, int R, int w,
              float lo, bool has_floor, std::int64_t slot, void* stream) {
    PrepArgs a{};
    a.tab = tab, a.qkv = qkv, a.kW = conv_w, a.alpha = alpha, a.dt_bias = dt_bias, a.a_log = a_log;
    a.q = q, a.k = k, a.v = v, a.beta = beta, a.gg = gg;
    a.h = (int) s.h, a.vd = (int) s.v, a.r = (int) s.r, a.w = w;
    a.C = a.h * kD + a.r * a.h * (kD + a.vd), a.units = a.C / kD;
    a.lo = lo, a.has_floor = has_floor ? 1 : 0, a.slot = slot;
    prep_kernel<<<dim3((unsigned) (a.units + 3) / 4 + 1, (unsigned) R), 128, 0, (cudaStream_t) stream>>>(a);
    ck("step gdp_prep");
}
void gdp_scan(const GdpRow* tab, const float* q, const float* k, const float* v, const float* decay, const float* beta,
              float* o, const GdpShapes& s, int R, int w, std::int64_t slot, void* stream) {
    const ScanArgs a{tab, q, k, v, decay, beta, o, (int) s.h, (int) s.v, (int) s.r, w, 1.0f / sqrtf((float) kD), slot};
    scan_kernel<<<dim3((unsigned) (R * s.h), (unsigned) (s.v + 7) / 8), 256, 0, (cudaStream_t) stream>>>(a);
    ck("step gdp_scan");
}
void attn_store(const AttnRow* tab, const float* ik0, const float* kn_w, const float* kn_b, float eps, const float* kk,
                const float* vv, int R, int w, void* stream) {
    store_kernel<<<(unsigned) (R * w), 128, 0, (cudaStream_t) stream>>>(tab, ik0, kn_w, kn_b, eps, kk, vv, w);
    ck("step attn_store");
}
void attn_picks(const AttnRow* tab, const float* iq, const float* iw, float iw_scale, int R, int w, int topk, float* score,
                std::int64_t stride, int* picks, float* margin, void* stream) {
    score_kernel<<<dim3(kScoreBlocks, (unsigned) R), 256, (size_t) w * 576, (cudaStream_t) stream>>>(
        tab, iq, iw, iw_scale, w, topk, score, stride);
    pick_kernel<<<(unsigned) (R * w), dsa::kTopkBlock, 0, (cudaStream_t) stream>>>(tab, w, topk, score, stride, picks, margin);
    ck("step attn_picks");
}
void attn(const AttnRow* tab, const float* q, const int* picks, int R, int w, int topk, int heads, float scl, float* parts,
          float* out, void* stream) {
    split_kernel<<<dim3((unsigned) (R * w), (unsigned) heads / 16, kSplits), 128, sizeof(AttnShared), (cudaStream_t) stream>>>(
        tab, q, picks, w, topk, heads, scl * 1.4426950408889634f, parts);
    merge_kernel<<<(unsigned) (R * w * heads), 256, 0, (cudaStream_t) stream>>>(parts, heads, out);
    ck("step attn");
}

}  // namespace nemochonk::kernels::step
#endif
