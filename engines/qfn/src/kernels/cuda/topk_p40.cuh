// src/kernels/cuda/topk_p40.cuh - a decode window's block top-k for Pascal (SAGUARO_TOPK_P40), the ids of block_topk_kernel.
// Included by qsa_select.cu inside its anonymous namespace.
//
// block_topk_wide_kernel reads a query's scores six times on one SM (15,000 blocks at 60K cells), and between its passes one
// thread walks 256 counts and 32 warps - a lone thread issues once every six cycles.  Here:
//   1. 1,024 evenly spaced scores, one a thread, give a bound: the top 16 bits of a key a little below the width-th largest.
//   2. one read of every score, four rows in flight, keeps the blocks at or above the bound in shared memory.
//   3. the radix threshold (block_topk_kernel's rule) over those; they hold at least `width` cells, so it is the same one.
//   4. the selected blocks as two bit maps (above the threshold, at it): their words are in block order, so two scans give every
//      word its place in the output, with ties to the lowest index as everywhere.
// Too few or too many candidates (ties), or more blocks than the maps hold: the wide kernel's six reads, in the same launch
// (tk_wide_body), with the digit of a pass and the warps' offsets by warp scans.
#pragma once

constexpr int TP_CAP = 3072, TP_WORDS = 2048;   // candidates, 32-block words of a map

__device__ __forceinline__ void tk_wide_body(int (*hist)[256], const float* __restrict__ sc, int64_t n_kv, int64_t n_bid, int64_t width,
                                             int32_t* __restrict__ out) {
    __shared__ int s_gt[TK_T / 32], s_eq[TK_T / 32];
    __shared__ int s_digit, s_above;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // rows of 32 blocks per warp
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    int my_n = 0, my_x = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += TK_T) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int sum = 0;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) sum += hist[w2][t];
            int x = sum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_down_sync(0xffffffffu, x, o);
                if (lane + o < 32) x += y;
            }
            my_n = sum;
            my_x = x;
            if (lane == 0) s_gt[warp] = x;
        }
        __syncthreads();
        if (t < 256) {
            int x = above + my_x;
            for (int w2 = warp + 1; w2 < 8; ++w2) x += s_gt[w2];
            // the highest digit whose cells and the higher ones' fill the width; digit 0 if none does
            if ((x >= width && x - my_n < width) || (t == 0 && x < width)) { s_digit = t; s_above = x - my_n; }
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);      // cells equal to thr that fit, lowest index first
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (warp == 0) {
        const int g2 = s_gt[lane], e2 = s_eq[lane];
        int e = e2;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, e, o);
            if (lane >= o) e += y;
        }
        const int eb = e - e2, take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
        int g = g2 + take;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, g, o);
            if (lane >= o) g += y;
        }
        s_gt[lane] = g - g2 - take;
        s_eq[lane] = eb;
    }
    __syncthreads();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        int pe = my_eq;                               // tied cells up to and with this lane
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

// the radix digit of a pass from its 256 counts: the highest one whose counts and the higher ones' reach `want`, 0 if none
// does; `above` becomes the counts over it
__device__ __forceinline__ int tp_digit(const int* hist, int want, int& above, int* s_w, int* s_out) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int n = 0, x = 0;
    if (t < 256) {
        x = n = hist[t];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_down_sync(0xffffffffu, x, o);
            if (lane + o < 32) x += y;
        }
        if (lane == 0) s_w[warp] = x;
    }
    __syncthreads();
    if (t < 256) {
        x += above;
        for (int w2 = warp + 1; w2 < 8; ++w2) x += s_w[w2];
        if ((x >= want && x - n < want) || (t == 0 && x < want)) { s_out[0] = t; s_out[1] = x - n; }
    }
    __syncthreads();
    above = s_out[1];
    return s_out[0];
}

__global__ void __launch_bounds__(TK_T) block_topk_p40_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                                                              int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ __align__(16) int pool[2 * TP_CAP + 2 * TP_WORDS];   // candidates' keys, blocks | the maps; the wide kernel's histograms
    __shared__ int hist[256], s_w[TK_T / 32], s_out[2], s_cnt;
    static_assert(sizeof(pool) >= TK_T / 32 * 256 * sizeof(int), "the wide kernel's histograms");
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31;
    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += TK_T) out[j] = j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int nb = n_bid + 1, last_w = n_kv - n_bid * R;
    bool ok = nb > 2 * TK_T && nb <= TP_WORDS * 32;   // (fewer: the six short reads cost less than the sample and the maps)
    if (ok) {
        uint32_t* s_key = reinterpret_cast<uint32_t*>(pool);
        int* s_idx = pool + TP_CAP;
        uint32_t *m_gt = reinterpret_cast<uint32_t*>(pool + 2 * TP_CAP), *m_eq = m_gt + TP_WORDS;
        // 1. the bound (the sample's expected share of the width, and four of its standard deviations)
        const uint32_t ks = order_key(sc[(int) ((unsigned) t * (unsigned) nb >> 10)]);
        const float e = (float) width * (float) TK_T / ((float) R * (float) nb);
        const int need = (int) (e + 4.0f * sqrtf(e)) + 4;
        uint32_t lb = 0;
        int above = 0;
#pragma unroll 1
        for (int shift = 24; shift >= 16; shift -= 8) {
            if (t < 256) hist[t] = 0;
            __syncthreads();
            if (shift == 24 || (ks >> 24) == (lb >> 24)) atomicAdd(&hist[(ks >> shift) & 255u], 1);
            __syncthreads();
            lb |= (uint32_t) tp_digit(hist, need, above, s_w, s_out) << shift;
            __syncthreads();
        }
        // 2. the candidates
        if (t == 0) s_cnt = 0;
        __syncthreads();
#pragma unroll 1
        for (int b0 = t; b0 - lane < nb; b0 += 4 * TK_T) {
            uint32_t k[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = b0 + j * TK_T;
                k[j] = __float_as_uint(sc[b < nb ? b : t]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = b0 + j * TK_T;
                const uint32_t key = order_key(__uint_as_float(k[j]));
                const bool in = key >= lb && (b < n_bid || (b == n_bid && last_w > 0));
                const uint32_t m = __ballot_sync(0xffffffffu, in);
                if (m == 0u) continue;
                const int lead = __ffs((int) m) - 1;
                int at = 0;
                if (lane == lead) at = atomicAdd(&s_cnt, __popc(m));
                at = __shfl_sync(0xffffffffu, at, lead) + __popc(m & ((1u << lane) - 1u));
                if (in && at < TP_CAP) { s_key[at] = key; s_idx[at] = b; }
            }
        }
        __syncthreads();
        const int n = s_cnt;
        ok = n <= TP_CAP && (n - 1) * R >= width;
        if (ok) {
            // 3. the threshold
            uint32_t thr = 0;
            above = 0;
#pragma unroll 1
            for (int shift = 24; shift >= 0; shift -= 8) {
                if (t < 256) hist[t] = 0;
                __syncthreads();
                const uint32_t hi = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                for (int i = t; i < n; i += TK_T) {
                    const uint32_t k = s_key[i];
                    if (((k ^ thr) & hi) == 0u) atomicAdd(&hist[(k >> shift) & 255u], s_idx[i] < n_bid ? R : last_w);
                }
                __syncthreads();
                thr |= (uint32_t) tp_digit(hist, width, above, s_w, s_out) << shift;
                __syncthreads();
            }
            // 4. the maps
            const int nw = (nb + 31) >> 5;
            for (int i = t; i < nw; i += TK_T) { m_gt[i] = 0u; m_eq[i] = 0u; }
            __syncthreads();
            for (int i = t; i < n; i += TK_T) {
                const uint32_t k = s_key[i];
                const int b = s_idx[i];
                if (k > thr) atomicOr(&m_gt[b >> 5], 1u << (b & 31));
                else if (k == thr) atomicOr(&m_eq[b >> 5], 1u << (b & 31));
            }
            __syncthreads();
            constexpr int PW = TP_WORDS / TK_T;   // words a thread, consecutive
            const int pw = (nw + TK_T - 1) >> 10;
            uint32_t g[PW], q[PW];
            int ng[PW], nq[PW], te = 0;
#pragma unroll
            for (int j = 0; j < PW; ++j) {
                const int i = t * pw + j;
                const bool in = j < pw && i < nw;
                g[j] = in ? m_gt[i] : 0u;
                q[j] = in ? m_eq[i] : 0u;
                const uint32_t lb1 = in && i == (n_bid >> 5) ? 1u << (n_bid & 31) : 0u;   // the last block's bit
                ng[j] = __popc(g[j]) * R - ((g[j] & lb1) ? R - last_w : 0);
                nq[j] = __popc(q[j]) * R - ((q[j] & lb1) ? R - last_w : 0);
                te += nq[j];
            }
            int left = (width - above) - ts_block_scan(te, s_w);   // the tied cells that still fit, lowest index first
            int tk[PW], sel = 0;
#pragma unroll
            for (int j = 0; j < PW; ++j) {
                tk[j] = left < 0 ? 0 : left > nq[j] ? nq[j] : left;
                left -= nq[j];
                sel += ng[j] + tk[j];
            }
            int32_t* dst = out + ts_block_scan(sel, s_w);
#pragma unroll 1
            for (int j = 0; j < PW; ++j) {
                uint32_t m = g[j] | (tk[j] > 0 ? q[j] : 0u);
                int rest = tk[j];
                while (m != 0u) {
                    const int i = __ffs((int) m) - 1, b = (t * pw + j) * 32 + i;
                    m &= m - 1u;
                    int w = b < n_bid ? R : last_w;
                    if (((q[j] >> i) & 1u) != 0u) { w = w < rest ? w : rest; rest -= w; }
                    for (int c = 0; c < w; ++c) *dst++ = b * R + c;
                }
            }
        }
    }
    if (!ok) tk_wide_body(reinterpret_cast<int (*)[256]>(pool), sc, n_kv, n_bid, width, out);
}

inline bool topk_p40_on() {   // a Pascal card, unless SAGUARO_TOPK_P40=0
    static const bool asked = [] { const char* v = std::getenv("SAGUARO_TOPK_P40"); return v == nullptr || v[0] != '0'; }();
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0, maj = 0;
    if (!asked || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (per_dev[dev] == 0)
        per_dev[dev] = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj == 6 ? 2 : 1;
    return per_dev[dev] == 2;
}
