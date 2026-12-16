// src/kernels/cuda/attn_p40.cuh - the int8 decode attention's chunk pass for Pascal GP102 (sm_61), bit for bit
// attn_chunk_kernel_pre75<1> (tools: p40 attention bench).  Included by qsa_decode_attn.cu inside its namespace.
//
// Pascal has no 32-bit integer multiply (three XMADs each, more for 64-bit row arithmetic), and the value pass ran one
// 64-bit address, one scale load, one finite test and one byte load per cell and thread: three quarters of the
// kernel's instructions.  Here a cell's K and V scales go to shared memory once per block (four per cell, already
// tested), a row is a 32-bit index shifted into an address, and eight cells' bytes are loaded together.  A value is
// code * scale as before (exact in a float: 8 x 11 bits), folded in the same ascending order.
#pragma once

__global__ void __launch_bounds__(THREADS) attn_chunk_p40(const float* __restrict__ q, QsaAttnPools p,
                                                          const int32_t* __restrict__ ids,
                                                          const int32_t* __restrict__ step, int n_kv_heads,
                                                          int page_size, float scale, float* __restrict__ part_acc,
                                                          float* __restrict__ part_m, float* __restrict__ part_l,
                                                          int n_chunks, int cap, long long scratch_stride) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    constexpr int SG = HD / KV_Q8_GROUP;          // scales per cell and side
    constexpr int NC = 1;
    static_assert(SG * CHUNK == THREADS, "one scale of each side per thread");
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ float sp[G][CHUNK];
    __shared__ float s_ks[CHUNK][SG], s_vs[CHUNK][SG];
    __shared__ int srow[CHUNK];                   // pool row of each cell, -1: masked
    __shared__ int s_masked;
    __shared__ uint32_t s_v[CHUNK * HD / 4];      // the cells' value codes
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    if (t == 0) s_masked = 0;
    // the lane's eight columns of every head's query, in registers: read from shared memory for each row of keys they were a
    // megabyte a block, the kernel's limit
    float4 qa[G], qb[G];
    {
        const float4* q4 = reinterpret_cast<const float4*>(q + (size_t) (kvh * G) * HD) + lane * 2;
#pragma unroll
        for (int h = 0; h < G; ++h) { qa[h] = __ldg(q4 + h * (HD / 4)); qb[h] = __ldg(q4 + h * (HD / 4) + 1); }
    }
    const int cell_i = t / SG, cell_g = t % SG;   // this thread's scale
    int row = -1;
    if (cell_i < n_here) {
        const int cell = ids[c0 + cell_i];
        const int pg = cell / page_size;
        const int page = p.page_table[pg];
        if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + (cell - pg * page_size);
    }
    float ks = 0.0f, vs = 0.0f;
    if (row >= 0) {
        const size_t o = (size_t) (unsigned) row * SG + cell_g;
        const uint16_t kb = p.k_scale[o], vb = p.v_scale[o];
        const float k0 = __half2float(__ushort_as_half(kb)), v0 = __half2float(__ushort_as_half(vb));
        ks = isfinite(k0) ? k0 : 0.0f;
        vs = isfinite(v0) ? v0 : 0.0f;
    }
    s_ks[cell_i][cell_g] = ks;
    s_vs[cell_i][cell_g] = vs;
    if (cell_g == 0) srow[cell_i] = row;
    __syncthreads();
    if (cell_g == 0 && cell_i < n_here && row < 0) s_masked = 1;
    const int hd = head_of_lane(lane);
    const int8_t* kq = p.k_q + lane * 8;
    // every code of the block's cells in flight at once, a warp's eight rows of keys and (four bytes a thread, not one) the
    // values, which the second half finds in shared memory: a round trip to the card's memory is longer than a round's arithmetic
    constexpr int KC = CHUNK / WARPS, VW = CHUNK * HD / 4 / THREADS, RW = HD / 4;
    int rr[KC];
    uint2 raw[KC];
    uint32_t vw[VW];
#pragma unroll
    for (int j = 0; j < KC; ++j) {
        rr[j] = srow[warp + WARPS * j];
        raw[j] = *reinterpret_cast<const uint2*>(kq + ((size_t) (unsigned) max(rr[j], 0) << 8));   // (a masked cell's are not used)
    }
#pragma unroll
    for (int j = 0; j < VW; ++j) {
        const int e = t + j * THREADS, rv = srow[e / RW];
        vw[j] = *reinterpret_cast<const uint32_t*>(p.v_q + ((size_t) (unsigned) max(rv, 0) << 8) + (e % RW) * 4);
    }
#pragma unroll 1
    for (int i = 0; i < KC; i += NC) {
        float kk[NC][8];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const float sc = s_ks[warp + WARPS * (i + j)][lane >> 3];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                kk[j][d] = (float) (signed char) (raw[j].x >> (8 * d)) * sc;
                kk[j][d + 4] = (float) (signed char) (raw[j].y >> (8 * d)) * sc;
            }
        }
        float pp[NC][16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
#pragma unroll
            for (int j = 0; j < NC; ++j)
                pp[j][h] = kk[j][0] * qa[h].x + kk[j][1] * qa[h].y + kk[j][2] * qa[h].z + kk[j][3] * qa[h].w +
                           kk[j][4] * qb[h].x + kk[j][5] * qb[h].y + kk[j][6] * qb[h].z + kk[j][7] * qb[h].w;
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
#pragma unroll
            for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
            const float sj = reduce12<false>(pp[j], lane);
            if ((lane & kRedOwn) == 0 && hd < G) sp[hd][warp + WARPS * (i + j)] = rr[j] >= 0 ? sj * scale : -FLT_MAX;
        }
#pragma unroll
        for (int j = 0; j + NC < KC; ++j) { rr[j] = rr[j + NC]; raw[j] = raw[j + NC]; }
    }
#pragma unroll
    for (int j = 0; j < VW; ++j) s_v[t + j * THREADS] = vw[j];
    __syncthreads();
    const bool oka = srow[lane] >= 0, okb = srow[lane + 32] >= 0;
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<false>(fmaxf(a, b));
        const float ea = oka ? __expf(a - m) : 0.0f;
        const float eb = okb ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<false>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // the weighted values: a thread takes HT heads of CT neighbouring columns, so a cell costs it one load of weights and one of
    // codes (all heads of one column were two loads and a byte). Each sum folds the cells in ascending order, as before.
    constexpr int HT = 4, CT = 2;
    const int hg = t % (G / HT), cg = t / (G / HT), sg = cg * CT / KV_Q8_GROUP;
    float acc[CT][HT];
#pragma unroll
    for (int d = 0; d < CT; ++d)
#pragma unroll
        for (int h = 0; h < HT; ++h) acc[d][h] = 0.0f;
    const auto fold = [&](const float4& w, uint32_t v, float sc) {
#pragma unroll
        for (int d = 0; d < CT; ++d) {
            const float x = (float) (signed char) (v >> (8 * d)) * sc;
            acc[d][0] = fmaf(w.x, x, acc[d][0]); acc[d][1] = fmaf(w.y, x, acc[d][1]);
            acc[d][2] = fmaf(w.z, x, acc[d][2]); acc[d][3] = fmaf(w.w, x, acc[d][3]);
        }
    };
    const float4* wp = reinterpret_cast<const float4*>(&spt[0][0]) + hg;
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(s_v) + cg;
    const float* cp = &s_vs[0][0] + sg;
    int c = 0;
    if (!s_masked) {
        constexpr int U = 4;
        for (; c + U <= n_here; c += U) {
            float4 w[U];
            uint32_t v[U];
            float sc[U];
#pragma unroll
            for (int j = 0; j < U; ++j) {
                w[j] = wp[(c + j) * (G / 4)];
                v[j] = vp[(c + j) * (HD / CT)];
                sc[j] = cp[(c + j) * SG];
            }
#pragma unroll
            for (int j = 0; j < U; ++j) fold(w[j], v[j], sc[j]);
        }
    }
    for (; c < n_here; ++c)
        if (srow[c] >= 0) fold(wp[c * (G / 4)], vp[c * (HD / CT)], cp[c * SG]);
    float* pa = part_acc + (size_t) (slot * G + hg * HT) * HD + cg * CT;
#pragma unroll
    for (int h = 0; h < HT; ++h)
#pragma unroll
        for (int d = 0; d < CT; ++d) pa[h * HD + d] = acc[d][h];
}

inline bool attn_p40_on() {   // a Pascal card, unless SAGUARO_ATTN_P40=0
    static const bool asked = [] { const char* v = std::getenv("SAGUARO_ATTN_P40"); return v == nullptr || v[0] != '0'; }();
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0, maj = 0;
    if (G != 8) return false;   // Qwen4's eight query heads a key head: the value pass's split (four heads, two columns a thread)
    if (!asked || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (per_dev[dev] == 0)
        per_dev[dev] = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj == 6 ? 2 : 1;
    return per_dev[dev] == 2;
}
