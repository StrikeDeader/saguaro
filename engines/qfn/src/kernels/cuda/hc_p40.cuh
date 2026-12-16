// src/kernels/cuda/hc_p40.cuh - the Q8_0 hyper-connection read for a Pascal die (P40: 30 SMs, no fast 2-byte loads).
// Included by fused_gr.cu inside its anonymous namespace.  Bitwise the outputs of gr_down_q8_kernel / gr_up_q8_kernel:
// the same values summed in the same order, only read, staged and scheduled differently.
//
// What was slow there (measured on a P40, 4 rows: 25 + 27 us for 2 x 2.2 MB, 9.5 us each at the memory's speed):
//   * the 34-byte blocks are read two bytes at a time, three loads per four codes;
//   * `down` re-read its staged activations for every row and held 86-124 registers a thread, so two of its blocks fit
//     an SM at once;
//   * each of the 128 `up` blocks redid the reduction of all partial sums (16 loads for each of T x 260 values).
// Here:
//   * a second copy of the weights in the order the lanes take them: 16-byte (down) and 8-byte (up) loads, one a row;
//   * `down` reads a staged value once for its four rows;
//   * the reduction is one small launch (hc_p40_mid) that leaves rs and lo, and `up` starts from those;
//   * an `up` warp owns whole columns (all four streams), so `mixed` needs no shared staging or second pass.
//
// Packed layouts (RD rows of `down`: LR, or LR + HC with the inject rows; the GGUF copy stays, the prompt path reads it):
//   down: codes  [kc][row][lane][step] u32 = 512 bytes a (kc, row), then scales [kc][row][bl][step] f32 = 64 bytes
//   up:   codes  [d][stream][lane][step] u32 = 256 bytes a row, then scales [d][stream][bl][step] fp16 = 16 bytes
constexpr bool kHcP40Shape = N == 2048 && HC == 4 && LR == 256;

struct HcP40Pack { const uint8_t* w; int rows; };

__global__ void hc_p40_pack_down(const uint8_t* __restrict__ q8, uint8_t* __restrict__ out, int rows) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int kr = (int) (i / 32), lane = (int) (i % 32), kc = kr / rows, row = kr % rows, bl = lane >> 3, sub = lane & 7;
    if (kc >= Q8_NKC) return;
    const uint8_t* r = q8 + (size_t) row * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
    uint32_t* w = reinterpret_cast<uint32_t*>(out + (size_t) kr * Q8_KC + lane * 16);
    float* sc = reinterpret_cast<float*>(out + (size_t) rows * D + (size_t) kr * 64);
    for (int s = 0; s < 4; ++s) {
        const uint8_t* b = r + (4 * s + bl) * Q8B;
        w[s] = q8_ld16(b + 2 + 4 * sub) | q8_ld16(b + 4 + 4 * sub) << 16;
        if (sub == 0) sc[bl * 4 + s] = q8_half(q8_ld16(b));
    }
}
__global__ void hc_p40_pack_up(const uint8_t* __restrict__ q8, uint8_t* __restrict__ out) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int rr = (int) (i / 32), lane = (int) (i % 32), d = rr / HC, c = rr % HC, bl = lane >> 3;
    if (rr >= D) return;
    const uint8_t* r = q8 + (size_t) (c * N + d) * (LR / 32) * Q8B;
    uint32_t* w = reinterpret_cast<uint32_t*>(out + (size_t) rr * LR + lane * 8);
    uint16_t* sc = reinterpret_cast<uint16_t*>(out + (size_t) D * LR + (size_t) rr * 16);
    for (int s = 0; s < 2; ++s) {
        const int v = 4 * lane + 128 * s;
        const uint8_t* b = r + (v >> 5) * Q8B;
        w[s] = q8_ld16(b + 2 + (v & 31)) | q8_ld16(b + 4 + (v & 31)) << 16;
        if ((lane & 7) == 0) sc[bl * 2 + s] = (uint16_t) q8_ld16(b);
    }
}

// (LR / 32 row groups, + 1 for the inject rows) x 16 column chunks: part[k][kc][row], ssg[k][kc]
template <int T>
__global__ void __launch_bounds__(THREADS) hc_p40_down(GrMulti m, const uint8_t* __restrict__ wb, int rows,
                                                       float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = s26ts::pow2_ceil(T), RPW = 4, RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, sub = lane & 7, bl = lane >> 3;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool active = !inj || warp < HC;
    const int row0 = inj ? LR + warp : (rg * WARPS + warp) * RPW;
    const int tk = s26ts::tsum_token<P>(lane);
    const bool owner = lane == s26ts::tsum_lane<P>(tk) && tk < T;
    uint4 q[RPW];
    float4 dq[RPW];
    if (active) {
        const size_t kr = (size_t) kc * rows + row0;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {   // (an inject warp has one row: the other three repeat it and are not written)
            const size_t i = kr + (inj ? 0 : r);
            q[r] = __ldg(reinterpret_cast<const uint4*>(wb + i * Q8_KC) + lane);
            dq[r] = __ldg(reinterpret_cast<const float4*>(wb + (size_t) rows * D + i * 64) + bl);
        }
    }
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 g = *reinterpret_cast<const float4*>(m.a[0].w_norm + col);
        // every token's loads first, in flight together: in a window these lines come from DRAM (the experts between two
        // reads evict them), and a load behind a branch or another token's arithmetic costs its whole latency again
        float4 rv[T], bv[T];
        float ij[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            rv[k] = *reinterpret_cast<const float4*>(a.R + col);
            bv[k] = *reinterpret_cast<const float4*>(a.apply ? a.bo_prev + (col - c * N) : a.R + col);
            ij[k] = *(a.apply ? a.inj_prev + c : a.R + col);
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float4 r = rv[k];
            if (m.a[k].apply) {
                const float gw = 2.0f * sigmoidf_(ij[k] / (float) HC);
                r.x = fmaf(bv[k].x, gw, r.x); r.y = fmaf(bv[k].y, gw, r.y);
                r.z = fmaf(bv[k].z, gw, r.z); r.w = fmaf(bv[k].w, gw, r.w);
            }
            // (spelled out: the compiler is free to contract the plain sum another way, one ulp of rs away)
            ssp[k] = __fmaf_rn(r.w, r.w, __fmaf_rn(r.z, r.z, __fmaf_rn(r.x, r.x, __fmul_rn(r.y, r.y))));
            *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    if (rg == 0) {
        const float v = s26ts::tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (!active) return;
    float acc[RPW][P];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int k = 0; k < P; ++k) acc[r][k] = 0.0f;
    // (one copy of the step's code: in a window every launch finds the instruction cache filled by the kernels before it, and
    // each KB of a kernel costs about 0.3 us - an unrolled loop of four passes is dearer to fetch than to count)
#pragma unroll 1
    for (int s = 0; s < Q8_SPB; ++s) {
        const int v = 32 * (4 * s + bl) + 4 * sub;
        float4 w[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            w[r] = q8_four(q[r].x, dq[r].x);
            q[r].x = q[r].y; q[r].y = q[r].z; q[r].z = q[r].w;
            dq[r].x = dq[r].y; dq[r].y = dq[r].z; dq[r].z = dq[r].w;
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                acc[r][k] = fmaf(w[r].x, x.x, acc[r][k]); acc[r][k] = fmaf(w[r].y, x.y, acc[r][k]);
                acc[r][k] = fmaf(w[r].z, x.z, acc[r][k]); acc[r][k] = fmaf(w[r].w, x.w, acc[r][k]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float v = s26ts::tsum<P>(acc[r], lane);
        if (owner && (r == 0 || !inj)) part[((size_t) tk * Q8_NKC + kc) * PR + row0 + r] = v;
    }
}

// two blocks of 130 threads a token: the 128 + 128 rows of lo and the 2 + 2 inject rows, then rs
template <int T>
__global__ void __launch_bounds__(130) hc_p40_mid(GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg) {
    const int k = blockIdx.x / 2, h = blockIdx.x & 1, t = threadIdx.x;
    const int r = t < LR / 2 ? h * (LR / 2) + t : LR + h * 2 + (t - LR / 2);
    const FusedGrArgs& a = m.a[k];
    float rs[HC], ps[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float ss = 0.0f, p = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) {
            ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
        }
        rs[c] = rsqrtf(ss / (float) N + a.eps);
        ps[c] = p;
    }
    float sum = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) sum = fmaf(rs[c], ps[c], sum);
    if (r < LR) {
        const float x = sum / (float) HC;
        a.lo[r] = x / (1.0f + __expf(-x));
    } else if (a.inject_out != nullptr && a.w_inject != nullptr) {   // (the original's condition)
        a.inject_out[r - LR] = sum;
    }
    if (h == 0 && t < HC) a.rs[t] = t == 0 ? rs[0] : t == 1 ? rs[1] : t == 2 ? rs[2] : rs[3];
}

// gr_q8_tail for a block of 4 warps (the second block of a 32-column group writes the q8_1 image), any T
__device__ __forceinline__ void hc_p40_tail(const GrMulti& m, int T, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == 1u;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int lane = threadIdx.x & 31, c0 = (d0 / 32) * 32;
    for (int k = threadIdx.x >> 5; k < T; k += 4) {
        const float xi = *reinterpret_cast<const volatile float*>(m.a[k].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

// 128 blocks of 4 warps, 16 columns each: a warp takes 4 columns, one after the other, the next one's weights in flight
template <int T>
__global__ void __launch_bounds__(128) hc_p40_up(GrMulti m, const uint8_t* __restrict__ wb) {
    constexpr int P = s26ts::pow2_ceil(T), NW = 4, ND = UPM_COLS, DPB = ND / NW;
    __shared__ __align__(16) float y[T][HC][ND];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, bl = lane >> 3, d0 = blockIdx.x * ND;
    const int tk = s26ts::tsum_token<P>(lane);
    const bool owner = lane == s26ts::tsum_lane<P>(tk) && tk < T;
    const uint8_t* wsc = wb + (size_t) D * LR;
    uint2 q[HC];
    uint32_t h[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const size_t rr = (size_t) (d0 + warp) * HC + c;
        q[c] = __ldg(reinterpret_cast<const uint2*>(wb + rr * LR) + lane);
        h[c] = __ldg(reinterpret_cast<const uint32_t*>(wsc + rr * 16) + bl);
    }
    float4 x[T][2];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        x[k][0] = __ldg(reinterpret_cast<const float4*>(m.a[k].lo) + lane);
        x[k][1] = __ldg(reinterpret_cast<const float4*>(m.a[k].lo) + 32 + lane);
    }
    for (int i = t; i < T * HC * (ND / 4); i += NW * 32) {   // the pending write and the normalized row, four columns a thread
        const int e = i & (ND / 4 - 1), c = (i / (ND / 4)) & (HC - 1), k = i / (HC * (ND / 4)), j = c * N + d0 + 4 * e;
        const FusedGrArgs& a = m.a[k];
        float4 r = *reinterpret_cast<const float4*>(a.R + j);
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + j);
        const float rs = a.rs[c];
        const float4 b = *reinterpret_cast<const float4*>(a.apply ? a.bo_prev + d0 + 4 * e : a.R + j);   // (not behind the branch)
        const float ij = *(a.apply ? a.inj_prev + c : a.R + j);
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(ij / (float) HC);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            *reinterpret_cast<float4*>(a.R_out + j) = r;
        }
        *reinterpret_cast<float4*>(&y[k][c][4 * e]) = make_float4(r.x * g.x * rs, r.y * g.y * rs, r.z * g.z * rs, r.w * g.w * rs);
    }
    __syncthreads();
    // one copy of two streams' step, four rows of weights in flight (see hc_p40_down on the code's size)
    float sum = 0.0f;
#pragma unroll 1
    for (int i = 0; i < DPB * HC; i += 2) {
        const int c = i & (HC - 1), dd = (i / HC) * NW + warp;
        uint2 qq[2] = {q[0], q[1]};
        const uint32_t hh[2] = {h[0], h[1]};
        q[0] = q[2]; q[1] = q[3]; h[0] = h[2]; h[1] = h[3];
        if (i + HC < DPB * HC) {
            const size_t rr = (size_t) (d0 + dd + NW) * HC + c;
            const uint2* qp = reinterpret_cast<const uint2*>(wb + rr * LR) + lane;
            const uint32_t* hp = reinterpret_cast<const uint32_t*>(wsc + rr * 16) + bl;
            q[2] = __ldg(qp); q[3] = __ldg(qp + LR / 8);
            h[2] = __ldg(hp); h[3] = __ldg(hp + 4);
        }
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const float4 w0 = q8_four(qq[z].x, q8_half(hh[z] & 0xffffu)), w1 = q8_four(qq[z].y, q8_half(hh[z] >> 16));
            float acc[P];
#pragma unroll
            for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float v = acc[k];
                v = fmaf(w0.x, x[k][0].x, v); v = fmaf(w0.y, x[k][0].y, v); v = fmaf(w0.z, x[k][0].z, v); v = fmaf(w0.w, x[k][0].w, v);
                v = fmaf(w1.x, x[k][1].x, v); v = fmaf(w1.y, x[k][1].y, v); v = fmaf(w1.z, x[k][1].z, v); v = fmaf(w1.w, x[k][1].w, v);
                acc[k] = v;
            }
            const float mine = s26ts::tsum<P>(acc, lane);
            // (not contracted: the other reads round the product to a float in shared memory before they add it)
            if (owner) sum = __fadd_rn(sum, __fmul_rn(y[tk][c + z][dd], sigmoidf_(mine)));
        }
        if (c + 2 == HC) {
            if (owner) m.a[tk].mixed[d0 + dd] = sum / (float) HC;
            sum = 0.0f;
        }
    }
    if (m.a[0].q8_mixed != nullptr) hc_p40_tail(m, T, d0);   // SAGUARO_QFUSE
}
