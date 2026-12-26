// models/nemochonk/kernels/read_attn.cu - the sparse attention layer of a prompt read on Turing's (and later) tensor
// cores: the indexer's scores (INT8) and the attention over each token's picks (FP16).  The shapes are QFN's
// (engines/qfn: qsa_select.cu block_scores_sm75, qsa_prompt_attn.cu's 32-cell online softmax); every query head of the
// layer shares one K/V head, so 16 heads are one m16 tile.
#include "nemochonk/kernels/read_attn.hpp"

#include "nemochonk/kernels/dsa.hpp"

#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include "nemochonk/kernels/attn_tc.cuh"
#endif

#include <cmath>
#include <stdexcept>
#include <string>

namespace nemochonk::kernels {

#if defined(__HIPCC__)
bool read_index_scores(const float*, const float*, const std::int8_t*, const float*, int, int, int, int, int, float*, void*) {
    return false;
}
bool read_attention(const float*, const std::int8_t*, long long, const float*, long long, const int*, int, int, int, int,
                    int, float, float*, void*) {
    return false;
}
#else

namespace {

// ---- the scores.  A block: 8 warps x 4 queries (an m16 tile = 4 queries x 4 heads) against kTpc tiles of 32 keys.
// The queries are rounded to 8 bits a 32-value block as score_i8's are, the block sums exact: its numbers with the
// heads added in another order.
constexpr int kQT = 32, kNK = 32, kTpc = 8, kKS = 128 + 16;

__global__ void __launch_bounds__(256, 2) scores_kernel(const float* iq, const float* iw, const std::int8_t* kcode,
                                                        const float* kscale, int n0, int T, int n, float* out) {
    __shared__ __align__(16) std::int8_t sk[kNK * kKS];
    __shared__ float ss[kNK];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int q0 = blockIdx.x * kQT;
    uint32_t a[8][2];
    float qs[4][2], wh[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int qg = q0 + warp * 4 + (gid >> 2) + 2 * half;
        const bool live = qg < T;
        const float* src = iq + (size_t) (live ? qg : 0) * 512 + (gid & 3) * 128 + 4 * tig;
        wh[half] = live ? iw[(size_t) qg * 4 + (gid & 3)] : 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 v0 = live ? *reinterpret_cast<const float4*>(src + 32 * b) : zero;
            const float4 v1 = live ? *reinterpret_cast<const float4*>(src + 32 * b + 16) : zero;
            float m = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                            fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const float id = m > 0.0f ? 127.0f / m : 0.0f;
            qs[b][half] = m > 0.0f ? __half2float(__float2half_rn(m / 127.0f)) : 0.0f;
            auto pack = [&](const float4& v) {
                return ((uint32_t) __float2int_rn(v.x * id) & 255u) | (((uint32_t) __float2int_rn(v.y * id) & 255u) << 8) |
                       (((uint32_t) __float2int_rn(v.z * id) & 255u) << 16) | ((uint32_t) __float2int_rn(v.w * id) << 24);
            };
            a[2 * b][half] = pack(v0);
            a[2 * b + 1][half] = pack(v1);
        }
    }
    for (int it = 0; it < kTpc; ++it) {
        const int s0 = (blockIdx.y * kTpc + it) * kNK;
        if (s0 >= n) break;
        __syncthreads();
        {
            const int r = t >> 3, s = s0 + r;
            const int4 v = s < n ? *reinterpret_cast<const int4*>(kcode + (size_t) s * 128 + 16 * (t & 7)) : make_int4(0, 0, 0, 0);
            *reinterpret_cast<int4*>(sk + r * kKS + 16 * (t & 7)) = v;
            if ((t & 7) == 0) ss[r] = s < n ? kscale[s] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                uint32_t b[4];   // the k steps 4 g .. 4 g + 3 of 16 values
                ldsm4(b, sk + (c * 8 + (lane & 7)) * kKS + g * 64 + (lane >> 3) * 16);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int d[4] = {0, 0, 0, 0};
                    const int kk = 4 * g + 2 * h, blk = 2 * g + h;
                    mma_s8(d, a[kk][0], a[kk][1], b[2 * h]);
                    mma_s8(d, a[kk + 1][0], a[kk + 1][1], b[2 * h + 1]);
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[e] += (float) d[e] * qs[blk][e >> 1];
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = c * 8 + 2 * tig + j, s = s0 + r;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float v = fmaxf(acc[half * 2 + j], 0.0f) * wh[half];
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    const int qg = q0 + warp * 4 + (gid >> 2) + 2 * half;
                    if ((gid & 3) == 0 && qg < T && s < n) out[(size_t) qg * n + s] = s <= n0 + qg ? v * ss[r] : -HUGE_VALF;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128, 3) attn_kernel(const float* q, const std::int8_t* code, long long cs,
                                                      const float* scale, long long sstr, const int* picks, int topk,
                                                      int n0, int heads, float scl2, float* out) {
    extern __shared__ __align__(16) unsigned char raw[];
    AttnShared& S = *reinterpret_cast<AttnShared*>(raw);
    const int tok = blockIdx.x, n = min(n0 + tok + 1, topk);
    const size_t at = ((size_t) tok * heads + blockIdx.y * 16) * 256;
    float acc[8][4];
    attn_body(S, q + at, code, cs, scale, sstr, picks + (size_t) tok * topk, n, 0, n, scl2, acc);
    attn_put(acc, out + at, [&](int h) { return 1.0f / S.lsum[h]; });
}

}  // namespace

bool read_index_scores(const float* iq, const float* iw, const std::int8_t* kcode, const float* kscale, int n0, int T,
                       int n, int heads, int dim, float* out, void* stream) {
    if (heads != 4 || dim != 128 || T <= 0 || n <= 0 || (reinterpret_cast<std::uintptr_t>(kcode) & 15) || !tensor_cores())
        return false;
    scores_kernel<<<dim3((unsigned) (T + kQT - 1) / kQT, (unsigned) (n + kTpc * kNK - 1) / (kTpc * kNK)), 256, 0,
                    (cudaStream_t) stream>>>(iq, iw, kcode, kscale, n0, T, n, out);
    ck("read_index_scores");
    return true;
}

bool read_attention(const float* q, const std::int8_t* code, long long cs, const float* scale, long long ss,
                    const int* picks, int topk, int n0, int T, int heads, int dim, float scl, float* out, void* stream) {
    if (heads <= 0 || heads % 16 || dim != 256 || dsa::kKvBlock != 128 || T <= 0 || cs % 16 ||
        (reinterpret_cast<std::uintptr_t>(code) & 15) || !tensor_cores())
        return false;
    attn_kernel<<<dim3((unsigned) T, (unsigned) heads / 16), 128, sizeof(AttnShared), (cudaStream_t) stream>>>(
        q, code, cs, scale, ss, picks, topk, n0, heads, scl * 1.4426950408889634f, out);
    ck("read_attention");
    return true;
}

#endif

}  // namespace nemochonk::kernels
