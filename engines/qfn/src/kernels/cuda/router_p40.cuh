// src/kernels/cuda/router_p40.cuh - the MoE entry of a window in one launch for a Pascal die: the router projection, the
// experts' q8_1 image of its input, the top-k and the all-resident plan.  Included by native_router.cu (its helpers).
// Those were four launches in a row (P40, 4 rows: 13 + 16 + 10 + 3 us and the gaps between them, 48 us before the first
// expert starts), three of them one or a few warps of work behind a launch's fixed cost.
//
// Bitwise the four launches' outputs:
//   logits   bf16_f32_mmvf_multi_kernel<256>: its thread t sums pairs t, t + 256, ... and the 8 warps' sums are added in a
//            32-lane butterfly.  Here one warp owns a row: lane L keeps the 8 threads 32 w + L apart (one accumulator
//            each), the warp sums are one transposed butterfly (s26_tsum.cuh), and the last three levels add the same pairs.
//   xq       quantize_q8_1_rows' blocks, from the staged input.
//   ids, w   route_row (route_multi's body), plan: resident_plan_body, both run by the last block to finish its rows.
// The top-k of one row by one warp, for a row with no turbo drop / skip (route_row otherwise): the same softmax, then each
// lane's sorted K best and five exchange levels that keep the K best of two lists - independent operations, where the rank
// loop is a chain of K x 10 dependent shuffles. The order is route_row's (value descending, then the smaller expert id), and
// the kept weights are summed by the winners' lanes in rank order as there, so ids and weights are its bits.
// id_out: the picks (the plan reads them without going through memory).
__device__ __forceinline__ bool p40_before(uint32_t ka, uint32_t ia, uint32_t kb, uint32_t ib) { return ka > kb || (ka == kb && ia < ib); }
__device__ __forceinline__ void p40_order(uint32_t& ka, uint32_t& ia, uint32_t& kb, uint32_t& ib) {   // (a, b) -> (first, second)
    const bool sw = p40_before(kb, ib, ka, ia);
    const uint32_t k = sw ? kb : ka, i = sw ? ib : ia;
    kb = sw ? ka : kb; ib = sw ? ia : ib;
    ka = k; ia = i;
}
__device__ __forceinline__ void p40_route_row(const float* logits, int32_t* __restrict__ ids, float* __restrict__ weights, int tk, int lane,
                                              uint8_t* id_out) {
    constexpr int V = 8, K = 8;
    logits += (size_t) tk * 256; ids += (size_t) tk * K; weights += (size_t) tk * K;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) { values[i] = expf(values[i] - maximum); sum += values[i]; }
    const float reciprocal = 1.0f / warp_sum(sum);
    uint32_t key[V], id[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        float v = values[i] * reciprocal;
        if (__isnanf(v)) v = -FLT_MAX;
        key[i] = router_pick::mono(v);
        id[i] = (uint32_t) (lane + 32 * i);
    }
    // 8 values: Batcher's odd-even merge sort, 19 comparators in 6 levels
    static constexpr int net[19][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6}, {5, 7}, {1, 2}, {5, 6},
                                       {0, 4}, {1, 5}, {2, 6}, {3, 7}, {2, 4}, {3, 5}, {1, 2}, {3, 4}, {5, 6}};
#pragma unroll
    for (int c = 0; c < 19; ++c) p40_order(key[net[c][0]], id[net[c][0]], key[net[c][1]], id[net[c][1]]);
#pragma unroll 1
    for (int off = 16; off > 0; off >>= 1) {   // two sorted lists of 8 -> their 8 first, sorted: a[i] against b[7 - i], then a bitonic merge
        uint32_t kb[V], ib[V];
#pragma unroll
        for (int i = 0; i < V; ++i) { kb[i] = __shfl_xor_sync(0xffffffffu, key[i], off); ib[i] = __shfl_xor_sync(0xffffffffu, id[i], off); }
#pragma unroll
        for (int i = 0; i < V; ++i)
            if (p40_before(kb[V - 1 - i], ib[V - 1 - i], key[i], id[i])) { key[i] = kb[V - 1 - i]; id[i] = ib[V - 1 - i]; }
#pragma unroll
        for (int d = 4; d > 0; d >>= 1)
#pragma unroll
            for (int i = 0; i < V; ++i)
                if ((i & d) == 0) p40_order(key[i], id[i], key[i + d], id[i + d]);
    }
    float selected_sum = 0.0f;
#pragma unroll
    for (int r = 0; r < K; ++r)
        if ((int) (id[r] & 31u) == lane) selected_sum += router_pick::unmono(key[r]);
    const float inverse = 1.0f / max(warp_sum(selected_sum), 6.103515625e-5f);
#pragma unroll
    for (int r = 0; r < K; ++r)
        if (lane == r) { ids[r] = (int32_t) id[r]; weights[r] = router_pick::unmono(key[r]) * inverse; id_out[tk * K + r] = (uint8_t) id[r]; }
}
// resident_plan_body for rows of distinct picks (no turbo): an expert's entries are the tokens of its bit mask, so its
// count, an entry's rank in it and its first entry need no walk over the entries. Entry e = tk * 8 + r, thread e owns it.
__device__ __forceinline__ void p40_plan(const uint8_t* sid, int n_tok, const ResidentPlanArgs& pa) {
    constexpr int K = 8, NE = 256;
    __shared__ uint32_t s_mask[NE];
    __shared__ int32_t s_first[NE], s_tot[2];
    __shared__ int s_bad;
    const int t = threadIdx.x, n = n_tok * K, lane = t & 31;
    if (t < NE) s_mask[t] = 0u;
    if (t == 0) { s_bad = 0; s_tot[0] = 0; s_tot[1] = 0; }
    const int e = t < n ? (int) sid[t] : 0, tk = t / K;
    const int slot = t < n ? pa.res[e] : 0;
    __syncthreads();
    if (t < n) atomicOr(&s_mask[e], 1u << tk);
    if (slot < 0) s_bad = 1;
    __syncthreads();
    if (s_bad) {   // (as resident_plan_body without a skip word)
        if (t == 0) {
            pa.pl[0] = 0; pa.pl[1] = 0; pa.pl[2] = 0;
            if (pa.plan_err != nullptr) { *pa.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    const uint32_t mask = t < n ? s_mask[e] : 0u;
    const bool first = t < n && (mask & ((1u << tk) - 1u)) == 0u;
    const int mine = first ? (__popc(mask) << 16) | 1 : 0;
    int pre = mine;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int up = __shfl_up_sync(0xffffffffu, pre, d); if (lane >= d) pre += up; }
    int32_t* start = pa.pl + 4;
    int32_t* dst = start + pa.capx + 1;
    int32_t* tok = dst + pa.capx;
    const long long ptr_off = ((4 + (pa.capx + 1) + 2 * pa.capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pa.pl + ptr_off);
    const unsigned long long where = first ? (unsigned long long) (pa.cache_base + (pa.slot_off ? (size_t) pa.slot_off[slot] : (size_t) slot * (size_t) pa.blob)) : 0ull;
    // the second warp's entries follow the first's
    if (t == 31) s_tot[0] = pre;
    if (t == 63) s_tot[1] = pre;
    __syncthreads();
    const int base = pre - mine + (t >= 32 ? s_tot[0] : 0);
    if (first) { start[base & 0xffff] = base >> 16; ptr[base & 0xffff] = where; s_first[e] = base >> 16; }
    __syncthreads();
    if (t < n) {
        const int o = s_first[e] + __popc(mask & ((1u << tk) - 1u));
        dst[o] = t;
        tok[o] = tk;
    }
    if (t == 0) {
        const int tot = s_tot[0] + s_tot[1], groups = tot & 0xffff, entries = tot >> 16;
        start[groups] = entries;
        (pa.pl + ptr_off + 4 * pa.capx)[0] = entries;
        pa.pl[0] = groups; pa.pl[1] = entries; pa.pl[2] = 0;
    }
}
template <int T, int NW>
__global__ void __launch_bounds__(NW * 32) route_plan_p40(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                          float* logits, int32_t* ids,
                                                          float* weights, const TurboRoute tr, P40Q81* __restrict__ xq,
                                                          const ResidentPlanArgs pa, unsigned* __restrict__ done, float* __restrict__ scratch,
                                                          const uint16_t* __restrict__ wg, float* __restrict__ gate) {
    constexpr int N = 2048, NE = 256, K = 8, TS = T < 4 ? T : 4, GP = (T + 3) / 4;
    constexpr int PT = s26ts::pow2_ceil(TS), P = 8 * PT, S = 32 / P;   // value j = 8 k + w ends in lanes [j S, j S + S)
    __shared__ __align__(16) float sx[TS][N];
    __shared__ int last;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, row = blockIdx.x * NW + warp;
    const bool lossy = t < T && ((tr.drop != nullptr && tr.drop[t] != 0) || (tr.skip != nullptr && tr.skip[t] != 0));   // (read early: only the last block uses it)
    // One more block than the rows need, for two things. First it runs the tail - the top-k and the plan, one block's work - on
    // scratch buffers: a P40 fetches a kernel's code from the card's memory, line after line, the first time an SM reaches it in a
    // launch (the kernels in between have filled the caches), and this is 13 KB of straight code the real tail then finds in the
    // L2. Then it is the projection of one more row, the shared expert's gate (wg -> gate[t]; every warp computes it, warp 0
    // writes it): on its own that row is a launch behind the experts. bf16_f32_mmvf_multi_kernel<256>'s sums for a row, too.
    const bool dry = blockIdx.x == NE / NW;
    __shared__ uint8_t sid[T * K];
    __shared__ int turbo;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(dry ? wg : w + (size_t) row * N) + lane;
    float* lg = logits;
    ResidentPlanArgs pz = pa;
    if (dry) {   // (scores - zeros, never written -, picks, weights, a plan)
        float* z = scratch;
        logits = z; ids = reinterpret_cast<int32_t*>(z + T * NE); weights = z + T * NE + T * K;
        pz.pl = reinterpret_cast<int32_t*>(z + T * NE + 2 * T * K); pz.plan_err = nullptr; pz.capx = T * K;
    }
#pragma unroll 1
    for (int phase = dry ? 0 : 1; phase < 3; ++phase) {   // 0, 1: the extra block's tail, then its row; 1, 2: the others' rows, then the tail
    if (phase == 1) {
    if (dry && wg == nullptr) return;
    uint32_t wv[8], wn[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] = __ldg(wr + 32 * i);
#pragma unroll 1
    for (int g = 0; g < GP; ++g) {
        const int kn = T - 4 * g < TS ? T - 4 * g : TS;
        for (int i = t; i < kn * (N / 4); i += NW * 32)
            reinterpret_cast<float4*>(&sx[0][0])[i] = reinterpret_cast<const float4*>(x + (size_t) g * 4 * N)[i];
        __syncthreads();
        float acc[P];
#pragma unroll
        for (int j = 0; j < P; ++j) acc[j] = 0.0f;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {   // pair 32 (8 q + i) + lane: the block kernel's thread 32 i + lane, its round q
#pragma unroll
            for (int i = 0; i < 8; ++i) wn[i] = __ldg(wr + 32 * (((q + 1) & 3) * 8 + i));   // the next round's, in flight
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float w0 = __uint_as_float(wv[i] << 16), w1 = __uint_as_float(wv[i] & 0xffff0000u);
#pragma unroll
                for (int k = 0; k < TS; ++k) {
                    const float2 v = reinterpret_cast<const float2*>(&sx[k][0])[32 * (8 * q + i) + lane];
                    acc[k * 8 + i] = __fmaf_rn(w0, v.x, acc[k * 8 + i]);
                    acc[k * 8 + i] = __fmaf_rn(w1, v.y, acc[k * 8 + i]);
                }
                wv[i] = wn[i];
            }
        }
        float v = s26ts::tsum<P>(acc, lane);
        v += __shfl_xor_sync(0xffffffffu, v, 4 * S);
        v += __shfl_xor_sync(0xffffffffu, v, 2 * S);
        v += __shfl_xor_sync(0xffffffffu, v, S);
        if (lane % (8 * S) == 0 && lane / (8 * S) < kn) {
            const int tk = 4 * g + lane / (8 * S);
            if (!dry) lg[(size_t) tk * NE + row] = v;
            else if (warp == 0) gate[tk] = v;
        }
        for (int b = row; b < kn * (N / 32) && !dry; b += NE) {   // one q8_1 block a warp and round
            const float xi = sx[b / (N / 32)][(b % (N / 32)) * 32 + lane];
            const float amax = warp_max(fabsf(xi)), sum = warp_sum(xi), d = q8_1_finite(__fdiv_rn(amax, 127.0f));
            P40Q81* y = xq + (size_t) g * 4 * (N / 32) + b;
            // (q8_1_quant with its division pinned: this file is built with fast math, quantize_q8_1_rows' is not)
            const float q = amax == 0.0f ? 0.0f : roundf(__fdiv_rn(xi, d));
            y->qs[lane] = (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
        __syncthreads();
    }
    if (dry) return;
    __threadfence();
    __syncthreads();
    if (t == 0) last = atomicAdd(done, 1u) == NE / NW - 1;
    __syncthreads();
    if (!last) return;
    if (t == 0) *done = 0u;
    __threadfence();
    continue;
    }
    if (t == 0) turbo = 0;
    __syncthreads();
    if (lossy && !dry) turbo = 1;
    __syncthreads();
    if (turbo) {
        if (warp < T) route_row<NE, K>(logits, ids, weights, warp, lane, tr);
        __threadfence();
        __syncthreads();
        resident_plan_body<NW * 32>(ids, T * K, K, pz);
        return;   // (a real tail: the extra block never takes this way)
    }
    if (warp < T) p40_route_row(logits, ids, weights, warp, lane, sid);
    __syncthreads();
    p40_plan(sid, T, pz);
    }
}
