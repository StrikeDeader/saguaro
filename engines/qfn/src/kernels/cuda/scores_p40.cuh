// src/kernels/cuda/scores_p40.cuh - a decode window's block scores for Pascal (SAGUARO_SCORES_P40), the bits of
// block_scores_multi_kernel.  Included by qsa_select.cu inside its anonymous namespace.
//
// There a warp owns a block: four queries of four heads are 16 dots of 128 terms, 64 multiply-adds a lane, and 80 shuffles to
// sum them over the warp (19 in block_scores_halve_kernel, with the moves around them) - an issue-bound 60 us for 7.7 MB of keys
// at 60K cells, twice what the memory needs.  Here a thread owns a (query, head) and keeps its 128 query terms in registers: it
// makes all 32 of the warp's partial sums of a block and adds them in the butterfly's order by itself.  A warp scores two blocks
// at a time (four for one or two queries), the next two rounds' keys in flight.
#pragma once

constexpr int SC_W = 4, SC_F = IDX_DIM / 4;   // warps, float4 of a key

template <int SC_Q>   // query slots: 2 or 4
__global__ void __launch_bounds__(SC_W * 32) block_scores_p40_kernel(const float* __restrict__ pooled, const float* __restrict__ dead,
                                                                     const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                                                                     int nq, int64_t max_blocks, float* __restrict__ out) {
    constexpr int SC_V = SC_Q * IDX_HEADS, SC_B = SC_W * 32 / SC_V;   // dots of a block, blocks a round
    static_assert(32 % SC_V == 0 && SC_F == 32, "the lane layout below");
    constexpr int PT = SC_B * SC_F / (SC_W * 32);   // float4 a thread stages a round
    __shared__ __align__(16) float4 s_key[SC_B + 1][SC_F];   // the last one: the dead key
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int v = lane & (SC_V - 1), q = v / IDX_HEADS, h = v % IDX_HEADS, mb = warp * (32 / SC_V) + lane / SC_V;
    int top = -1, n_bid = -1, n_kv = 0;
#pragma unroll
    for (int i = 0; i < SC_Q; ++i) {
        const int b = i < nq ? __ldg(steps + i * kStepCount + kStepNBid) : -1;
        if (b > top) top = b;
        if (i == q) n_bid = b;
    }
    if ((int64_t) top >= max_blocks) top = (int) max_blocks - 1;
    int base = blockIdx.x * SC_B;
    if (base > top) return;
    if (q < nq) n_kv = __ldg(steps + q * kStepCount + kStepNKv);
    const int stride = gridDim.x * SC_B;
    float4 qr[SC_F];
    {
        const float4* qp = reinterpret_cast<const float4*>(q_idx + (q < nq ? q : 0) * IDX_HEADS * IDX_DIM + h * IDX_DIM);
#pragma unroll
        for (int i = 0; i < SC_F; ++i) qr[i] = __ldg(qp + i);
    }
    if (t < SC_F) s_key[SC_B][t] = reinterpret_cast<const float4*>(dead)[t];
    const float4* kp = reinterpret_cast<const float4*>(pooled);
    const int limit = (top + 1) * SC_F;
    float4 k0[PT], k1[PT], k2[PT];
#pragma unroll
    for (int i = 0; i < PT; ++i) {
        const int a = base * SC_F + t + i * SC_W * 32, b = a + stride * SC_F;
        k0[i] = kp[a < limit ? a : 0];
        k1[i] = kp[b < limit ? b : 0];
    }
#pragma unroll 1
    for (; base <= top; base += stride) {
#pragma unroll
        for (int i = 0; i < PT; ++i) {
            const int a = (base + 2 * stride) * SC_F + t + i * SC_W * 32;
            k2[i] = kp[a < limit ? a : 0];
        }
#pragma unroll
        for (int i = 0; i < PT; ++i) s_key[0][t + i * SC_W * 32] = k0[i];
        __syncthreads();
        const int b = base + mb;
        const float4* k = s_key[b == n_bid ? SC_B : mb];
        float d[SC_F / 2];
#pragma unroll
        for (int i = 0; i < SC_F / 2; ++i) {   // lanes i and i + 16 of the warp there, its first exchange
            const float4 x = k[i], y = k[i + SC_F / 2], qx = qr[i], qy = qr[i + SC_F / 2];
            const float lo = __fmaf_rn(x.w, qx.w, __fmaf_rn(x.z, qx.z, __fmaf_rn(x.x, qx.x, __fmul_rn(x.y, qx.y))));
            const float hi = __fmaf_rn(y.w, qy.w, __fmaf_rn(y.z, qy.z, __fmaf_rn(y.x, qy.x, __fmul_rn(y.y, qy.y))));
            d[i] = __fadd_rn(lo, hi);
        }
#pragma unroll
        for (int o = SC_F / 4; o > 0; o >>= 1)
#pragma unroll
            for (int i = 0; i < o; ++i) d[i] = __fadd_rn(d[i], d[i + o]);
        const float m = d[0] > 0.0f ? d[0] : 0.0f;
        const float m1 = __shfl_down_sync(0xffffffffu, m, 1), m2 = __shfl_down_sync(0xffffffffu, m, 2), m3 = __shfl_down_sync(0xffffffffu, m, 3);
        if (h == 0 && b <= n_bid && b <= top) {
            float score = __fadd_rn(__fadd_rn(__fadd_rn(m, m1), m2), m3);
            if (b == n_bid && n_kv % R != 0) score += 1e9f;
            out[(size_t) q * max_blocks + b] = score;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < PT; ++i) { k0[i] = k1[i]; k1[i] = k2[i]; }
    }
}

// the SMs of a Pascal card (two blocks of block_scores_p40_kernel fill one), 0: another card, or SAGUARO_SCORES_P40=0
inline int scores_p40_sms() {
    static const bool asked = [] { const char* v = std::getenv("SAGUARO_SCORES_P40"); return v == nullptr || v[0] != '0'; }();
    static int per_dev[64];   // 0 unknown, -1 no
    int dev = 0, maj = 0, n = 0;
    if (!asked || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (per_dev[dev] == 0)
        per_dev[dev] = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj == 6 &&
                       cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0 ? n : -1;
    return per_dev[dev] > 0 ? per_dev[dev] : 0;
}
// up to 8 queries, four a launch; false: not taken
inline bool scores_p40(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int nq, int64_t max_blocks,
                       float* out, cudaStream_t st) {
    const int sms = nq >= 1 && nq <= 8 && max_blocks < (1 << 24) ? scores_p40_sms() : 0;
    if (sms == 0) return false;
    for (int q0 = 0; q0 < nq; q0 += 4) {
        const int n = nq - q0 < 4 ? nq - q0 : 4;
        const float* qi = q_idx + q0 * IDX_HEADS * IDX_DIM;
        const int32_t* sp = steps + q0 * kStepCount;
        float* o = out + (size_t) q0 * max_blocks;
        if (n <= 2) block_scores_p40_kernel<2><<<(unsigned) (2 * sms), SC_W * 32, 0, st>>>(pooled, dead, qi, sp, n, max_blocks, o);
        else block_scores_p40_kernel<4><<<(unsigned) (2 * sms), SC_W * 32, 0, st>>>(pooled, dead, qi, sp, n, max_blocks, o);
    }
    return true;
}
