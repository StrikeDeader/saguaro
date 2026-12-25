// models/glimmer/kernels/glm_read_fp32.cuh - the prompt read's attention on cards without FP16 matrix cores, included
// by glm_read.cu.  A warp takes one position's 16 query heads: lane l holds the queries of heads 8 (l / 16) .. + 7 at
// dimensions 8 (l % 16) .. + 7.  A block's positions share the key tiles, in FP32 in shared memory.
#if defined(__maxnreg__)
#define GLM_ALL_REGS __maxnreg__(255)   // a launch bound of these shapes gets half the registers, and spills
#else
#define GLM_ALL_REGS                    // before CUDA 12.4
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
#define GLM_FP32_BODY 1
#endif

namespace fp32 {

constexpr int kBatch = 8;   // keys scored together

__device__ __forceinline__ const char* rec(const void* r0, const void* r1, const void* r2, const GlmReadKv& kv, int64_t i) {
    const int64_t e0 = kv.end[0], e1 = kv.end[1];
    const void* const r = i < e0 ? r0 : i < e1 ? r1 : r2;
    return (const char*) r + (i - (i < e0 ? 0 : i < e1 ? e0 : e1)) * kv.stride;
}

// Four values of a record from d4 on
template <bool Int4>
__device__ __forceinline__ float4 load4(const char* r, int d4) {
    if (Int4) {
        const uint32_t c = *(const uint16_t*) (r + d4 / 2), meta = *(const uint32_t*) (r + kHd / 2 + 4 * (d4 / 32));
        const float sc = __half2float(__ushort_as_half((unsigned short) meta));
        const float off = __half2float(__ushort_as_half((unsigned short) (meta >> 16)));
        return make_float4(((float) (c & 15u) + off) * sc, ((float) ((c >> 4) & 15u) + off) * sc,
                           ((float) ((c >> 8) & 15u) + off) * sc, ((float) (c >> 12) + off) * sc);
    }
    const uint2 h = *(const uint2*) (r + 2 * d4);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h.x)), b = __half22float2(*reinterpret_cast<const half2*>(&h.y));
    return make_float4(a.x, a.y, b.x, b.y);
}

/// One warp over kBatch staged keys, i0 the first: those at [lo, hi] scored, the online softmax, the values summed into
/// o.  `sum` covers heads 4 (l & 1) .. + 3 of the lane's eight, over its keys.  A tile's batches are a real loop: the
/// tile unrolled is more code than the card's instruction cache holds, at a third of the speed.
__device__ __forceinline__ void batch_attend(const float4* s_k, const float4* s_v, float4* s_p, const float (&qr)[8][8],
                                             int64_t i0, int64_t lo, int64_t hi, float scale, int l, float (&o)[8][8],
                                             float (&mx)[8], float (&sum)[4]) {
    const int hg = l >> 4, dl = l & 15;
    // the reduction below leaves lane l with key (l & 14) / 2 and heads 4 (l & 1) .. + 3 of its eight
    const int key_of = (l >> 1) & 7, h_of = 4 * (l & 1);
    float a[kBatch][8];   // [key][head]: the lane's part of the dots
#pragma unroll
    for (int k = 0; k < kBatch; ++k) {
        const float4 x = s_k[k * 32 + dl], y = s_k[k * 32 + 16 + dl];
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            float v = qr[h][0] * x.x;
            v = fmaf(qr[h][1], x.y, v), v = fmaf(qr[h][2], x.z, v), v = fmaf(qr[h][3], x.w, v);
            v = fmaf(qr[h][4], y.x, v), v = fmaf(qr[h][5], y.y, v), v = fmaf(qr[h][6], y.z, v);
            a[k][h] = fmaf(qr[h][7], y.w, v);
        }
    }
    // sum over the 16 lanes, each keeping half of what it holds a step: keys by bits 3, 2, 1, heads by bit 0
#pragma unroll
    for (int half = 4; half > 0; half >>= 1) {
        const bool up = (l & (2 * half)) != 0;
#pragma unroll
        for (int k = 0; k < half; ++k)
#pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float keep = up ? a[k + half][h] : a[k][h], give = up ? a[k][h] : a[k + half][h];
                a[k][h] = keep + __shfl_xor_sync(0xffffffffu, give, 2 * half);
            }
    }
    const bool up = (l & 1) != 0, sees = i0 + key_of >= lo && i0 + key_of <= hi;
    float s[4], top[8], re[8];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float keep = up ? a[0][h + 4] : a[0][h], give = up ? a[0][h] : a[0][h + 4];
        const float x = keep + __shfl_xor_sync(0xffffffffu, give, 1);
        s[h] = sees ? x * scale : -INFINITY;
        float m = s[h];
#pragma unroll
        for (int off = 2; off < 16; off <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        const float other = __shfl_xor_sync(0xffffffffu, m, 1);
        top[h] = up ? other : m, top[h + 4] = up ? m : other;
    }
    bool moved = false;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        top[h] = fmaxf(top[h], mx[h]);
        re[h] = mx[h] == top[h] ? 1.0f : expf(mx[h] - top[h]);   // equal covers -inf twice
        moved = moved || re[h] != 1.0f;
        mx[h] = top[h];
    }
    if (__any_sync(0xffffffffu, moved)) {
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int d = 0; d < 8; ++d) o[h][d] *= re[h];
    }
    float w[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        w[h] = sees ? expf(s[h] - (up ? mx[h + 4] : mx[h])) : 0.0f;
        sum[h] = fmaf(sum[h], up ? re[h + 4] : re[h], w[h]);
    }
    s_p[key_of * 4 + 2 * hg + (h_of >> 2)] = make_float4(w[0], w[1], w[2], w[3]);
    __syncwarp();
#pragma unroll
    for (int k = 0; k < kBatch; ++k) {
        const float4 w0 = s_p[k * 4 + 2 * hg], w1 = s_p[k * 4 + 2 * hg + 1];
        const float4 x = s_v[k * 32 + dl], y = s_v[k * 32 + 16 + dl];
        const float p[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w}, v[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
#pragma unroll
        for (int h = 0; h < 8; ++h)
#pragma unroll
            for (int d = 0; d < 8; ++d) o[h][d] = fmaf(p[h], v[d], o[h][d]);
    }
}

/// The lane's part of 16 query heads
__device__ __forceinline__ void load_q(const float* q0, float (&qr)[8][8]) {
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        const float4 a = *reinterpret_cast<const float4*>(q0 + h * kHd), b = *reinterpret_cast<const float4*>(q0 + h * kHd + 4);
        qr[h][0] = a.x, qr[h][1] = a.y, qr[h][2] = a.z, qr[h][3] = a.w;
        qr[h][4] = b.x, qr[h][5] = b.y, qr[h][6] = b.z, qr[h][7] = b.w;
    }
}
__device__ __forceinline__ void clear(float (&o)[8][8], float (&mx)[8], float (&sum)[4]) {
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        mx[h] = -INFINITY;
#pragma unroll
        for (int d = 0; d < 8; ++d) o[h][d] = 0.0f;
    }
    sum[0] = sum[1] = sum[2] = sum[3] = 0.0f;
}
/// The warp's sums of the lane's eight heads
__device__ __forceinline__ void all_sums(const float (&sum)[4], int l, float (&all)[8]) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float x = sum[h];
#pragma unroll
        for (int off = 2; off < 16; off <<= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
        const float other = __shfl_xor_sync(0xffffffffu, x, 1);
        all[h] = (l & 1) == 0 ? x : other, all[h + 4] = (l & 1) == 0 ? other : x;
    }
}

/// A block takes P positions, a warp each, and kKeys keys a tile; grid (position tiles, n_kv).
template <bool Int4, int P, int kKeys>
__global__ GLM_ALL_REGS void attn_kernel(GlmReadKv kv, const float* __restrict__ q, float* __restrict__ out,
                                                      int64_t pos0, int64_t m, int64_t n_heads, int64_t n_kv, int64_t window,
                                                      float scale) {
#if GLM_FP32_BODY
    // a quad: [key][half of the lane's 8 dimensions][lane % 16], neighbours for neighbouring lanes
    __shared__ float4 s_k[kKeys * 32], s_v[kKeys * 32];
    __shared__ float4 s_p[P][kBatch * 4];   // [key][lane / 16][half of its 8 heads]
    const int t = (int) threadIdx.x, l = t & 31, wid = t >> 5, hg = l >> 4, dl = l & 15;
    const int64_t first = (int64_t) blockIdx.x * P, row = first + wid, kvh = blockIdx.y, kvo = kvh * (kv.stride / n_kv);
    const bool live = row < m;
    float qr[8][8], o[8][8], mx[8], sum[4], all[8];
    load_q(q + (((live ? row : m - 1) * n_heads + kvh * kHeads + 8 * hg) * kHd + 8 * dl), qr);
    clear(o, mx, sum);
    const int64_t p = pos0 + row, hi = p - kv.pos0;
    const auto low = [&](int64_t at) { return window > 0 && at - window + 1 > kv.pos0 ? at - window + 1 - kv.pos0 : (int64_t) 0; };
    const int64_t lo = low(p), last = min(first + P, m) - 1 + pos0 - kv.pos0;
    for (int64_t i0 = low(pos0 + first); i0 <= last; i0 += kKeys) {
        __syncthreads();
        for (int u = t; u < kKeys * 64; u += 32 * P) {
            const int g = u & 31, key = (u >> 5) % kKeys, d4 = 8 * (g & 15) + 4 * (g >> 4);
            const bool side = u >= kKeys * 32;
            float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i0 + key < kv.len)
                x = load4<Int4>((side ? rec(kv.v[0], kv.v[1], kv.v[2], kv, i0 + key) : rec(kv.k[0], kv.k[1], kv.k[2], kv, i0 + key)) + kvo, d4);
            (side ? s_v : s_k)[key * 32 + g] = x;
        }
        __syncthreads();
        if (!live) continue;
        for (int b = 0; b < kKeys && i0 + b <= hi; b += kBatch)
            batch_attend(s_k + b * 32, s_v + b * 32, s_p[wid], qr, i0 + b, lo, hi, scale, l, o, mx, sum);
    }
    if (!live) return;
    all_sums(sum, l, all);
    float* const y0 = out + ((row * n_heads + kvh * kHeads + 8 * hg) * kHd + 8 * dl);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const float inv = all[g] > 0.0f ? 1.0f / all[g] : 0.0f;
        *reinterpret_cast<float4*>(y0 + g * kHd) = make_float4(o[g][0] * inv, o[g][1] * inv, o[g][2] * inv, o[g][3] * inv);
        *reinterpret_cast<float4*>(y0 + g * kHd + 4) = make_float4(o[g][4] * inv, o[g][5] * inv, o[g][6] * inv, o[g][7] * inv);
    }
#endif
}

/// decode_attn_kernel (glm_read.cu) for these cards: the same partials, P rows a block.
template <bool Int4, int P, int kKeys>
__global__ GLM_ALL_REGS void decode_kernel(const GlmKvView* __restrict__ views, const float* __restrict__ q,
                                               float* __restrict__ partials, int64_t rows, int64_t n_heads, int64_t n_kv,
                                               int64_t splits, float scale) {
#if GLM_FP32_BODY
    __shared__ float4 s_k[kKeys * 32], s_v[kKeys * 32];
    __shared__ float4 s_p[P][kBatch * 4];
    __shared__ GlmKvView sview[P];
    __shared__ DecodeRun srun[P];
    __shared__ int slead[P];
    __shared__ int64_t sat[P];
    const int t = (int) threadIdx.x, l = t & 31, wid = t >> 5, hg = l >> 4, dl = l & 15;
    const int64_t kvh = blockIdx.x % n_kv, first = (int64_t) (blockIdx.x / n_kv) * P, split = blockIdx.y;
    const int n = (int) min((int64_t) P, rows - first);
    const bool live = wid < n;
    if (live && l == 0) sview[wid] = views[(first + wid) * n_kv + kvh];
    __syncthreads();
    if (t == 0) decode_runs(sview, n, srun, slead, sat);
    __syncthreads();
    float qr[8][8], o[8][8], mx[8], sum[4], all[8];
    load_q(q + (((live ? first + wid : first) * n_heads + kvh * kHeads + 8 * hg) * kHd + 8 * dl), qr);
    clear(o, mx, sum);
    const int lead = live ? slead[wid] : -1;
    const int64_t lo = live ? sat[wid] : 0, hi = live ? lo + sview[wid].len - 1 : -1;
    for (int g = 0; g < n; ++g) {
        if (slead[g] != g) continue;
        const DecodeRun run = srun[g];
        const int64_t tiles = (run.len + kKeys - 1) / kKeys, end = (split + 1) * tiles / splits;
        for (int64_t tile = split * tiles / splits; tile < end; ++tile) {
            const int64_t i0 = tile * kKeys;
            __syncthreads();
            for (int u = t; u < kKeys * 64; u += 32 * P) {
                const int e = u & 31, key = (u >> 5) % kKeys, d4 = 8 * (e & 15) + 4 * (e >> 4);
                const bool side = u >= kKeys * 32;
                const int64_t i = i0 + key;
                float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (i < run.len)
                    x = load4<Int4>(i < run.wrap ? (side ? run.v0 : run.k0) + i * run.stride
                                                 : (side ? run.v1 : run.k1) + (i - run.wrap) * run.stride, d4);
                (side ? s_v : s_k)[key * 32 + e] = x;
            }
            __syncthreads();
            if (lead != g) continue;
            for (int b = 0; b < kKeys && i0 + b <= hi; b += kBatch)
                batch_attend(s_k + b * 32, s_v + b * 32, s_p[wid], qr, i0 + b, lo, hi, scale, l, o, mx, sum);
        }
    }
    if (!live) return;
    all_sums(sum, l, all);
    float* const part = partials + (((first + wid) * n_kv + kvh) * splits + split) * (kHeads * (2 + kHd));
#pragma unroll
    for (int h = 0; h < 8; ++h) {
        float* const y = part + (8 * hg + h) * (2 + kHd);
        if (dl == 0) *reinterpret_cast<float2*>(y) = make_float2(mx[h], all[h]);
#pragma unroll
        for (int d = 0; d < 8; d += 2) *reinterpret_cast<float2*>(y + 2 + 8 * dl + d) = make_float2(o[h][d], o[h][d + 1]);
    }
#endif
}

}  // namespace fp32
