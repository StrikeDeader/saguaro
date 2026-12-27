// models/glimmer/kernels/glm_read_split.cuh - a global layer's prompt-read attention on Turing's matrix cores, included by
// glm_read.cu inside its anonymous namespace.  Against read_attn_kernel: the keys are cut into ranges (split-K, the
// decode's partials and merge), so a narrow pass still fills the card; 16 positions share a staged tile, not 8; tiles
// alternate between two buffers, so a tile costs one barrier and its load runs behind the tile before; the INT4 unpack is
// packed FP16 arithmetic; the softmax keeps a loose reference and rescales only when a score passes it by kLoose.
// tests/glm_read_split_test.cpp runs this file on the host: it defines GLM_SPLIT_HOST, the types and the warp's operations.
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750) || defined(GLM_SPLIT_HOST)
#define GLM_SPLIT_BODY 1
constexpr float kLoose = 4.0f;       // log2: a weight stays below 16, far inside FP16
constexpr uint32_t kSplitV = kSplitTile * 2 * kHd;   // bytes of a tile's K
constexpr float kNoKey = -1.0e30f;   // the reference before the first key (finite: x - ref must not be NaN)

#if !defined(GLM_SPLIT_HOST)
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
// Four 8 x 8 FP16 tiles from an address in shared memory: ldmatrix (glm_read.cu) on a ready address
template <bool Trans>
__device__ __forceinline__ void split_tiles(uint32_t (&b)[4], uint32_t at) {
    if (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(at));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(at));
}
__device__ __forceinline__ half2 as_half2(uint32_t x) { return *reinterpret_cast<half2*>(&x); }
__device__ __forceinline__ uint32_t split_shared(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
#endif

// A thread's part of a tile: eight K and eight V values of one key, as stored
struct RawEight {
    uint32_t k, k_meta, v, v_meta;
};
__device__ __forceinline__ RawEight split_load(const GlmReadKv& kv, int tile, int kvo, int t) {
    const int i = tile * kSplitTile + (t >> 4);
    if (i >= (int) kv.len) return {0, 0, 0, 0};   // scale 0: zeros
    const int e0 = (int) kv.end[0];
    const bool host = i < e0;   // a global store: the host tier, then one run in VRAM
    const int64_t at = (int64_t) (host ? i : i - e0) * (int) kv.stride + kvo;
    const char *const k = (const char*) (host ? kv.k[0] : kv.k[1]) + at, *const v = (const char*) (host ? kv.v[0] : kv.v[1]) + at;
    const int code = 4 * (t & 15), meta = kHd / 2 + (t & 12);
    return {*(const uint32_t*) (k + code), *(const uint32_t*) (k + meta), *(const uint32_t*) (v + code), *(const uint32_t*) (v + meta)};
}
// (q + offset) * scale as (q - 8) * scale + round((offset + 8) * scale): two FP16 roundings where the f32 form has one, and a
// group around zero leaves the second next to nothing to round (it would be the same error in all of a key's 32 values)
__device__ __forceinline__ int4 split_eight(uint32_t c, uint32_t meta) {
    const half2 so = as_half2(meta);
    const half s = __low2half(so);
    const half2 ss = __half2half2(s), b = __half2half2(__hmul(s, __hadd(__high2half(so), __ushort_as_half(0x4800))));   // 8
    const half2 bias = __half2half2(__ushort_as_half(0xe408));   // -1032
    int x[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        x[w] = (int) bits(__hfma2(__hadd2(as_half2(glm_split_code_pair(c, w)), bias), ss, b));
    }
    return make_int4(x[0], x[1], x[2], x[3]);
}

// One warp over 16 staged keys, `seen` of them visible to it.  Scores are log2 weights: `scale` holds log2(e).
// `keys`: the first one's K in shared memory, its V kSplitV on.  The buffers stand on 256 bytes, a key's, so a xor of the
// address reaches the skewed place (glm_split_slot) of an even number of eights.
__device__ __forceinline__ void split_attend(uint32_t keys, const uint32_t (&aq)[kHd / 16][4], int seen, float scale, int l,
                                             float (&o)[kHd / 8][4], float (&ref)[2], float (&sum)[2]) {
    const int c2 = 2 * (l & 3);
    const uint32_t row = keys + 256 * (l & 7), kat = row + 16 * ((l >> 3) ^ (l & 7));
    float s[2][4];
#pragma unroll
    for (int n = 0; n < 2; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
    for (int k = 0; k < kHd / 16; k += 2)
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            uint32_t b[4];
            split_tiles<false>(b, (kat ^ (32 * k)) + 2048 * n);
            mma(s[n], aq[k], b[0], b[1]);
            mma(s[n], aq[k + 1], b[2], b[3]);
        }
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int c = 0; c < 4; ++c) s[n][c] *= scale;
    if (seen < 16) {
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                if (8 * n + c2 + (c & 1) >= seen) s[n][c] = -INFINITY;
    }
    float top[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) top[r] = fmaxf(fmaxf(s[0][2 * r], s[0][2 * r + 1]), fmaxf(s[1][2 * r], s[1][2 * r + 1]));
    if (__any_sync(0xffffffffu, top[0] > ref[0] + kLoose || top[1] > ref[1] + kLoose)) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float x = fmaxf(top[r], ref[r]);
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
            x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
            const float re = ex2(ref[r] - x);
            ref[r] = x, sum[r] *= re;
#pragma unroll
            for (int n = 0; n < kHd / 8; ++n) o[n][2 * r] *= re, o[n][2 * r + 1] *= re;
        }
    }
    const uint32_t vat = row + kSplitV + 2048 * ((l >> 3) & 1) + 16 * ((l >> 4) ^ (l & 7));
    uint32_t ap[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x = ex2(s[i >> 1][2 * (i & 1)] - ref[i & 1]), y = ex2(s[i >> 1][2 * (i & 1) + 1] - ref[i & 1]);
        sum[i & 1] += x + y;
        ap[i] = bits(__float22half2_rn(make_float2(x, y)));
    }
#pragma unroll
    for (int n = 0; n < kHd / 8; n += 2) {
        uint32_t b[4];
        split_tiles<true>(b, vat ^ (16 * n));
        mma(o[n], ap, b[0], b[1]);
        mma(o[n + 1], ap, b[2], b[3]);
    }
}
#endif

/// Grid (position tiles x n_kv, splits); partials as glimmer_splitk.hpp lays them out, a unit = position x n_kv + K/V head.
__global__ __launch_bounds__(32 * kSplitPos, 1) void read_split_kernel(GlmReadKv kv, const float* __restrict__ q,
                                                                       float* __restrict__ partials, int64_t pos0, int64_t m,
                                                                       int64_t n_heads, int64_t n_kv, int64_t splits,
                                                                       float scale) {
#if defined(GLM_SPLIT_BODY)
    __shared__ __align__(256) int4 st[2][2][kSplitTile * kHd / 8];   // [buffer][K, V]
    const int t = (int) threadIdx.x, l = t & 31, r4 = l >> 2, j = l & 3;
    const int64_t kvh = blockIdx.x % n_kv, first = (int64_t) (blockIdx.x / n_kv) * kSplitPos, row = first + (t >> 5);
    const bool live = row < m;
    const int kvo = (int) kvh * ((int) kv.stride / (int) n_kv);
    uint32_t aq[kHd / 16][4];
    {
        const float* const q0 = q + ((live ? row : m - 1) * n_heads + kvh * kHeads) * kHd;
#pragma unroll
        for (int k = 0; k < kHd / 16; ++k)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float* const f = q0 + (r4 + 8 * (i & 1)) * kHd + k * 16 + 8 * (i >> 1) + j;   // slots 2j, 2j + 1
                aq[k][i] = bits(__float22half2_rn(make_float2(f[0], f[4])));
            }
    }
    float o[kHd / 8][4];
#pragma unroll
    for (int n = 0; n < kHd / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float ref[2] = {kNoKey, kNoKey}, sum[2] = {0.0f, 0.0f};
    const int hi = (int) (pos0 + row);
    const int64_t last = pos0 + min(first + kSplitPos, m) - 1;
    const int tiles = (int) (last / kSplitTile) + 1;
    int tile = (int) glm_split_begin(tiles, splits, blockIdx.y);
    const int end = (int) glm_split_begin(tiles, splits, blockIdx.y + 1);
    const auto put = [&](int at, const RawEight& w) {
        const int to = glm_split_slot(t >> 4, t & 15);
        st[at & 1][0][to] = split_eight(w.k, w.k_meta);
        st[at & 1][1][to] = split_eight(w.v, w.v_meta);
    };
    // the tile after next is on its way from the card's memory while this one is attended to
    RawEight raw = split_load(kv, tile, kvo, t);
    put(tile, raw);
    raw = split_load(kv, tile + 1, kvo, t);
    for (; tile < end; ++tile) {
        __syncthreads();   // this tile stands; every warp has left the other buffer
        if (tile + 1 < end) {
            put(tile + 1, raw);
            raw = split_load(kv, tile + 2, kvo, t);
        }
        const int seen = live ? glm_split_visible(hi, tile) : 0;
        for (int base = 0; base < seen; base += 16)
            split_attend(split_shared(st) + 2 * kSplitV * (tile & 1) + 256 * base, aq, seen - base, scale, l, o, ref, sum);
    }
    if (!live) return;
    float* const part = partials + ((row * n_kv + kvh) * splits + blockIdx.y) * (kHeads * (2 + kHd));
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 1);
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2);
        float* const y = part + (r4 + 8 * r) * (2 + kHd);
        if (j == 0) y[0] = ref[r] * 0.693147180559945f, y[1] = sum[r];
#pragma unroll
        for (int n = 0; n < kHd / 8; ++n) y[2 + 8 * n + j] = o[n][2 * r], y[2 + 8 * n + j + 4] = o[n][2 * r + 1];
    }
#endif
}
