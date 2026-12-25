// models/glimmer/kernels/glm_read_rdna4.cuh - glm_read_attn's kernel on RDNA 4 (gfx12, wave32), included by glm_read.cu
// inside its anonymous namespace in a HIP build.  A warp takes one position: its 16 query heads are the matrix cores'
// columns, so a lane keeps one head's scores (8 keys of each 16) and its own softmax; P stands where V's product wants it.
#if defined(__GFX12__)
__device__ __forceinline__ const char* rec(const void* const (&r)[3], const GlmReadKv& kv, int64_t i) {
    const int64_t e0 = kv.end[0], e1 = kv.end[1];
    const int s = i < e0 ? 0 : i < e1 ? 1 : 2;
    return (const char*) r[s] + (i - (s == 0 ? 0 : s == 1 ? e0 : e1)) * kv.stride;
}
// A tile of kTile keys in fragment order, lane l at [..][l]: K [16 keys][dims / 16] (key l % 16, dims 8 (l / 16) ..),
// V [16 keys][dims / 16] (dim l % 16, keys 8 (l / 16) ..).  Keys past the end are zero.
template <bool Int4>
__device__ __forceinline__ void stage(const GlmReadKv& kv, int64_t i0, int64_t kvo, h8v (*sk)[kHd / 16][32],
                                      h8v (*sv)[kHd / 16][32], int t) {
    for (int u = t; u < kTile * (kHd / 8) * 2; u += 32 * kBlockPos) {
        const int o = u % (kHd / 8), key = (u / (kHd / 8)) % kTile, side = u / (kTile * (kHd / 8)), k = key & 15;
        h8v x = {};
        if (i0 + key < kv.len) x = eight<Int4>((side ? rec(kv.v, kv, i0 + key) : rec(kv.k, kv, i0 + key)) + kvo, 8 * o);
        if (side == 0) {
            sk[key >> 4][o >> 1][16 * (o & 1) + k] = x;
        } else {
            _Float16* const d = (_Float16*) &sv[key >> 4][o >> 1][16 * (k >> 3) + 8 * (o & 1)];
#pragma unroll
            for (int j = 0; j < 8; ++j) d[8 * j + (k & 7)] = x[j];
        }
    }
}
#endif

/// A block takes kBlockPos positions, a warp each; grid (position tiles, n_kv).
template <bool Int4>
__global__ __launch_bounds__(32 * kBlockPos) void read_attn_kernel(GlmReadKv kv, const float* __restrict__ q, float* __restrict__ out,
                                                                   int64_t pos0, int64_t m, int64_t n_heads, int64_t n_kv,
                                                                   int64_t window, float scale) {
#if defined(__GFX12__)
    __shared__ h8v sk[kTile / 16][kHd / 16][32], sv[kTile / 16][kHd / 16][32];
    const int t = (int) threadIdx.x, l = t & 31, hi = l >> 4;
    const int64_t first = (int64_t) blockIdx.x * kBlockPos, row = first + (t >> 5);
    const bool live = row < m;
    const int64_t kvh = blockIdx.y, kvo = kvh * (kv.stride / n_kv);
    const int64_t head = ((live ? row : m - 1) * n_heads + kvh * kHeads + (l & 15)) * kHd;
    h8v bq[kHd / 16];
#pragma unroll
    for (int k = 0; k < kHd / 16; ++k)
        bq[k] = __builtin_convertvector(*(const wmma_f8*) (q + head + 16 * k + 8 * hi), h8v);
    wmma_f8 o[kHd / 16];
#pragma unroll
    for (int n = 0; n < kHd / 16; ++n) o[n] = wmma_f8{};
    float mx = -INFINITY, sum = 0.0f;
    // index i of the keys is position kv.pos0 + i; this row sees [lo, top]
    const int64_t p = pos0 + row, top = p - kv.pos0;
    const auto low = [&](int64_t at) { return window > 0 && at - window + 1 > kv.pos0 ? at - window + 1 - kv.pos0 : (int64_t) 0; };
    const int64_t lo = low(p);
    const int64_t last = min(first + kBlockPos, m) - 1 + pos0 - kv.pos0;
    for (int64_t i0 = low(pos0 + first); i0 <= last; i0 += kTile) {
        maya::kernels::lds_sync();
        stage<Int4>(kv, i0, kvo, sk, sv, t);
        maya::kernels::lds_sync();
        if (!live || i0 > top) continue;
        wmma_f8 s[kTile / 16];
        float best = mx;
        float tile = -INFINITY;
#pragma unroll
        for (int n = 0; n < kTile / 16; ++n) {
            s[n] = wmma_f8{};
#pragma unroll
            for (int k = 0; k < kHd / 16; ++k) s[n] = mma_f16(sk[n][k][l], bq[k], s[n]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t at = i0 + 16 * n + 8 * hi + i;
                s[n][i] = at >= lo && at <= top ? s[n][i] * scale : -INFINITY;
                tile = fmaxf(tile, s[n][i]);
            }
        }
        best = fmaxf(best, fmaxf(tile, __shfl_xor_sync(0xffffffffu, tile, 16)));
        const float re = mx == best ? 1.0f : expf(mx - best);   // equal covers -inf twice
        mx = best;
        sum *= re;
#pragma unroll
        for (int n = 0; n < kHd / 16; ++n) o[n] *= re;
#pragma unroll
        for (int k = 0; k < kTile / 16; ++k) {
            h8v w;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = s[k][i] == -INFINITY ? 0.0f : expf(s[k][i] - mx);
                sum += x;
                w[i] = (_Float16) x;
            }
#pragma unroll
            for (int n = 0; n < kHd / 16; ++n) o[n] = mma_f16(sv[k][n][l], w, o[n]);
        }
    }
    if (!live) return;
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
    for (int n = 0; n < kHd / 16; ++n) *(wmma_f8*) (out + head + 16 * n + 8 * hi) = o[n] * inv;
#endif
}
