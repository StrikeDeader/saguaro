// models/glimmer/kernels/glm_decode_rdna4.cuh - the split-K decode of FP16 and INT4-g32 records on RDNA 4 (gfx12, wave32), included by
// glm_attn.cu inside its anonymous namespace in a HIP build: glm_decode_tc_kernel's statistics in one pass (an online
// softmax, as the prompt read's), K straight from the records into the matrix cores' lanes.
/// A warp a (unit, split); 16 query heads a K/V head, head_dim 128.
template <bool Int4>
__global__ __launch_bounds__(32) void glm_decode_rdna4_kernel(const GlmKvView* __restrict__ views, const float* __restrict__ q,
                                                              float* __restrict__ partials, int64_t n_heads, int64_t n_kv,
                                                              int64_t splits, float scale) {
#if defined(__GFX12__)
    constexpr int kD = 128, kN = kD / 16;
    __shared__ h8v sv[kN][32];
    const int l = threadIdx.x, hi = l >> 4, c = l & 15;
    const int64_t unit = blockIdx.x, split = blockIdx.y;
    const GlmKvView view = views[unit];
    int64_t c0 = 0, c1 = 0;
    maya::kernels::glm_splitk_chunk_range(view.len, splits, split, &c0, &c1);
    float* const pr = partials + (unit * splits + split) * maya::kernels::glm_splitk_partial_stride(16, kD) + c * (2 + kD);
    const float* const qr = q + (unit / n_kv * n_heads + unit % n_kv * 16 + c) * kD;
    h8v bq[kN];
#pragma unroll
    for (int k = 0; k < kN; ++k) bq[k] = __builtin_convertvector(*(const wmma_f8*) (qr + 16 * k + 8 * hi), h8v);
    wmma_f8 o[kN];
#pragma unroll
    for (int n = 0; n < kN; ++n) o[n] = wmma_f8{};
    float mx = -INFINITY, sum = 0.0f;
    for (int64_t i0 = c0; i0 < c1; i0 += 16) {
        const int n_val = (int) min((int64_t) 16, c1 - i0);
        const char* const kr = c < n_val ? (const char*) maya::kernels::glm_view_kptr(view, i0 + c) : nullptr;
        wmma_f8 s = wmma_f8{};
#pragma unroll
        for (int k = 0; k < kN; ++k) s = mma_f16(kr ? eight<Int4>(kr, 16 * k + 8 * hi) : h8v{}, bq[k], s);
        float best = mx;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = 8 * hi + i < n_val ? s[i] * scale : -INFINITY;
            best = fmaxf(best, s[i]);
        }
        best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, 16));
        const float re = mx == best ? 1.0f : expf(mx - best);   // equal covers -inf twice
        mx = best;
        sum *= re;
        h8v w;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = s[i] == -INFINITY ? 0.0f : expf(s[i] - mx);
            sum += x;
            w[i] = (_Float16) x;
        }
        // V's tile, key x eight dims a step, laid down as the matrix cores read it: lane = dim % 16, keys 8 (l / 16) ..
        maya::kernels::lds_sync();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int at = l + 32 * u, key = at & 15, d8 = at >> 4;
            const h8v x = key < n_val ? eight<Int4>((const char*) maya::kernels::glm_view_vptr(view, i0 + key), 8 * d8) : h8v{};
            _Float16* const d = (_Float16*) &sv[d8 >> 1][16 * (key >> 3) + 8 * (d8 & 1)];
#pragma unroll
            for (int j = 0; j < 8; ++j) d[8 * j + (key & 7)] = x[j];
        }
        maya::kernels::lds_sync();
#pragma unroll
        for (int n = 0; n < kN; ++n) o[n] = mma_f16(sv[n][l], w, o[n] * re);
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 16);
    if (hi == 0) {
        pr[0] = mx;
        pr[1] = sum;
    }
#pragma unroll
    for (int n = 0; n < kN; ++n)
#pragma unroll
        for (int i = 0; i < 8; ++i) pr[2 + 16 * n + 8 * hi + i] = o[n][i];
#endif
}
