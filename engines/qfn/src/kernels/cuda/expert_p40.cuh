// src/kernels/cuda/expert_p40.cuh - the Q5_K gate / up and Q6_K gate / up and down products of the Qwen4 experts for a P40,
// the pre-1.4 sm61_grp_kernel's values bit for bit (the reporter's issue #16 summation order - NOT row_dot's tree, so not
// token-identical to SAGUARO_SM61_EXPERT_GRP=0's).  Since 1.4 (PLAN-sm61-q5k-q6k-experts) sm61_grp_kernel itself runs
// row_dot's tree, and these kernels - which were measured faster than the smem-staged kernel they mirror - sit behind
// the p40_expert setting, on by default again (D-063, issue #34): on it, they take the Q5_K / Q6_K gate/up and Q6_K
// down calls with these (old) values; off it, sm61_grp_kernel takes them with row_dot's bits.
// sm61_grp_kernel copies 16 rows to shared memory: 25 KB a block, so two blocks fit an SM and 16 of its 64 warps run - too few to
// hide a DRAM load.  Here a lane takes its 16-byte pieces straight to registers (the next piece in flight while it computes on this
// one), shared memory holds the activations only, and up to EB tokens of an expert share one read and one decode of its weights.
struct P40Q5 { uint4 h, l, m; };
__device__ __forceinline__ P40Q5 p40_q5_load(const uint8_t* b, int p, int q) {
    P40Q5 r;
    r.h = __ldg(reinterpret_cast<const uint4*>(b));                        // dm, scales
    r.m = __ldg(reinterpret_cast<const uint4*>(b + 16) + q);               // qh
    r.l = __ldg(reinterpret_cast<const uint4*>(b + 48) + 2 * p + q);       // qs
    return r;
}
template<int NW, int EB>
__global__ void __launch_bounds__(NW * 32) p40_gu_q5_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent,
                                                            const block_q8_1* __restrict__ x, int n_ff, float* __restrict__ o0, float* __restrict__ o1) {
    static_assert(sizeof(block_q5_K) == 176 && offsetof(block_q5_K, dm) == 0 && offsetof(block_q5_K, scales) == 4 && offsetof(block_q5_K, qh) == 16 &&
                  offsetof(block_q5_K, qs) == 48, "q5_K");
    constexpr int NT = NW * 32, W = 16, RB = NT / W, NB = kGeoN / 256, ROW = NB * 176, NH = kGeoN / 16, IT = NB * 8 / W;
    STRATA_SHARED_ALIGN16(int32_t, s_q, EB * NH * 4);
    __shared__ float s_d[EB * NH];
    __shared__ int s_b[EB * NH];
    const int tid = threadIdx.x, t = tid % W, sub = tid / W, r = blockIdx.x * RB + sub;
    const int p = (t >> 1) & 3, q = t & 1, ng = *n_groups;
    bool first = true;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* row = (const uint8_t*) grp_ptr[g] + (size_t) r * ROW + (size_t) (t >> 3) * 176;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int eb = e0; eb < e1; eb += EB) {
            P40Q5 c = p40_q5_load(row, p, q);
            const int ne = e1 - eb < EB ? e1 - eb : EB;
            if (!first) __syncthreads();
            first = false;
            for (int i = tid; i < ne * NH; i += NT) {
                const int h = i % NH;
                const block_q8_1* xb = x + (size_t) ent[eb + i / NH] * (kGeoN / 32) + (h >> 1);
                const int* s = reinterpret_cast<const int*>(xb->qs) + 4 * (h & 1);
                int4 v; v.x = s[0]; v.y = s[1]; v.z = s[2]; v.w = s[3];
                s_d[i] = __low2float(xb->ds);
                reinterpret_cast<int4*>(s_q)[i] = v;
                s_b[i] = STRATA_DP4A(v.x, 0x01010101, STRATA_DP4A(v.y, 0x01010101, STRATA_DP4A(v.z, 0x01010101, STRATA_DP4A(v.w, 0x01010101, 0))));
            }
            __syncthreads();
            float s[EB];
#pragma unroll
            for (int e = 0; e < EB; ++e) s[e] = 0.0f;
#pragma unroll
            for (int it = 0; it < IT; ++it) {
                P40Q5 n = c;
                if (it + 1 < IT) n = p40_q5_load(row + (size_t) (it + 1) * (W / 8) * 176, p, q);
                const int kb = it * (W / 8) + (t >> 3), h0 = (kb * 8 + 2 * p) * 2 + q, h1 = h0 + 2;
                const uint32_t lv[4] = { c.l.x, c.l.y, c.l.z, c.l.w }, mv[4] = { c.m.x, c.m.y, c.m.z, c.m.w };
                int w0[4], w1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t vh = mv[j] >> (2 * p);
                    w0[j] = (int) ((lv[j] & 0x0F0F0F0Fu) | ((vh << 4) & 0x10101010u));
                    w1[j] = (int) (((lv[j] >> 4) & 0x0F0F0F0Fu) | ((vh << 3) & 0x10101010u));
                }
                // k_scale_min(scales, 2 p), from the registers
                const int jm = 16 * (p & 1);
                const uint32_t c0 = c.h.y >> jm, c2 = c.h.z >> jm, c4 = c.h.w >> jm, hi = (uint32_t) -(int32_t) (p >= 2);
                const uint32_t a0s = ((c0 & 0x3f3f) & ~hi) | (((c4 & 0x0f0f) | ((c0 & 0xc0c0) >> 2)) & hi);
                const uint32_t a1s = ((c2 & 0x3f3f) & ~hi) | ((((c4 >> 4) & 0x0f0f) | ((c2 & 0xc0c0) >> 2)) & hi);
                const float2 dm = __half22float2(*reinterpret_cast<const half2*>(&c.h.x));
                const float sc0 = (float) (a0s & 255), sc1 = (float) (a0s >> 8), mn0 = (float) (a1s & 255), mn1 = (float) (a1s >> 8);
#pragma unroll
                for (int e = 0; e < EB; ++e) {
                    if (e >= ne) break;
                    const int b0 = e * NH + h0, b1 = e * NH + h1;
                    const int4 y0 = reinterpret_cast<const int4*>(s_q)[b0], y1 = reinterpret_cast<const int4*>(s_q)[b1];
                    const int a0 = STRATA_DP4A(w0[3], y0.w, STRATA_DP4A(w0[2], y0.z, STRATA_DP4A(w0[1], y0.y, STRATA_DP4A(w0[0], y0.x, 0))));
                    const int a1 = STRATA_DP4A(w1[3], y1.w, STRATA_DP4A(w1[2], y1.z, STRATA_DP4A(w1[1], y1.y, STRATA_DP4A(w1[0], y1.x, 0))));
                    const float d0 = s_d[b0], d1 = s_d[b1];
                    s[e] += dm.x * (d0 * ((float) a0 * sc0) + d1 * ((float) a1 * sc1)) - dm.y * (d0 * ((float) s_b[b0] * mn0) + d1 * ((float) s_b[b1] * mn1));
                }
                c = n;
            }
#pragma unroll
            for (int e = 0; e < EB; ++e) {
                if (e >= ne) break;
                float v = s[e];
#pragma unroll
                for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (t == 0) (r >= n_ff ? o1 : o0)[(size_t) (eb + e) * n_ff + (r >= n_ff ? r - n_ff : r)] = v;
            }
        }
    }
}

// the Q6_K down product: 210-byte blocks, so a piece starts at any even address
struct P40Q6 { uint32_t v[2][6]; int s0, s4; float d; };
__device__ __forceinline__ void p40_q6_raw(const uint8_t* b, uint32_t* v) {   // the six aligned words from the 8-byte word that holds b[0]
    const uint2* a = reinterpret_cast<const uint2*>(reinterpret_cast<uintptr_t>(b) & ~(uintptr_t) 7);
    const uint2 x = __ldg(a), y = __ldg(a + 1), z = __ldg(a + 2);
    v[0] = x.x; v[1] = x.y; v[2] = y.x; v[3] = y.y; v[4] = z.x; v[5] = z.y;
}
__device__ __forceinline__ void p40_q6_take(const uint32_t* v, int al, uint32_t* o) {   // al = b & 15
    const int odd = (al & 2) << 3;
    const bool w1 = al & 4;
    uint32_t c[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) c[i] = w1 ? v[i + 1] : v[i];
    // 64-bit shifts, not __funnelshift_r (a CUDA-only intrinsic): the HIP build compiles this source too
    // (sm61_expert_grp.cuh's Q6_K / Q8_0 branches, s2_expert_grouped.cu's load_x_chunk); odd is 0 or 16, < 32.
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = (uint32_t) ((((unsigned long long) c[i + 1] << 32) | c[i]) >> odd);
}
__device__ __forceinline__ void p40_q6_load(const uint8_t* b, int h, int c, int q, P40Q6& r) {
    p40_q6_raw(b + 64 * h + 32 * c + 16 * q, r.v[0]);
    p40_q6_raw(b + 128 + 32 * h + 16 * q, r.v[1]);
    const signed char* sc = reinterpret_cast<const signed char*>(b) + 192 + 8 * h + 2 * c + q;
    r.s0 = __ldg(sc); r.s4 = __ldg(sc + 4);
    r.d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(b + 208))));
}
template<int NW, int EB>
__global__ void __launch_bounds__(NW * 32) p40_down_q6_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent,
                                                              const block_q8_1* __restrict__ x, size_t down_off, int n_embd, float* __restrict__ out) {
    static_assert(sizeof(block_q6_K) == 210 && offsetof(block_q6_K, ql) == 0 && offsetof(block_q6_K, qh) == 128 && offsetof(block_q6_K, scales) == 192 &&
                  offsetof(block_q6_K, d) == 208, "q6_K");
    constexpr int NT = NW * 32, W = 8, RB = NT / W, NB = kGeoFF / 256, ROW = NB * 210, NH = kGeoFF / 16, IT = NB * 8 / W;
    STRATA_SHARED_ALIGN16(int32_t, s_q, EB * NH * 4);
    __shared__ float s_d[EB * NH];
    __shared__ int s_b[EB * NH];
    const int tid = threadIdx.x, t = tid % W, sub = tid / W, r = blockIdx.x * RB + sub;
    const int h = (t >> 2) & 1, c = (t >> 1) & 1, q = t & 1, ng = *n_groups;
    bool first = true;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* row = (const uint8_t*) grp_ptr[g] + down_off + (size_t) r * ROW;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int eb = e0; eb < e1; eb += EB) {
            P40Q6 w[IT];
#pragma unroll
            for (int it = 0; it < IT; ++it) p40_q6_load(row + it * 210, h, c, q, w[it]);
            const int ne = e1 - eb < EB ? e1 - eb : EB;
            if (!first) __syncthreads();
            first = false;
            for (int i = tid; i < ne * NH; i += NT) {
                const int hh = i % NH;
                const block_q8_1* xb = x + (size_t) (eb + i / NH) * (kGeoFF / 32) + (hh >> 1);
                const int* s = reinterpret_cast<const int*>(xb->qs) + 4 * (hh & 1);
                int4 v; v.x = s[0]; v.y = s[1]; v.z = s[2]; v.w = s[3];
                s_d[i] = __low2float(xb->ds);
                reinterpret_cast<int4*>(s_q)[i] = v;
                s_b[i] = STRATA_DP4A(v.x, 0x01010101, STRATA_DP4A(v.y, 0x01010101, STRATA_DP4A(v.z, 0x01010101, STRATA_DP4A(v.w, 0x01010101, 0))));
            }
            __syncthreads();
            float s[EB];
#pragma unroll
            for (int e = 0; e < EB; ++e) s[e] = 0.0f;
#pragma unroll
            for (int it = 0; it < IT; ++it) {
                const int al = (int) (reinterpret_cast<uintptr_t>(row + it * 210) & 15);
                uint32_t l[4], m[4];
                p40_q6_take(w[it].v[0], al, l);
                p40_q6_take(w[it].v[1], al, m);
                int w0[4], w1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t vh = m[j] >> (2 * c);
                    w0[j] = (int) ((l[j] & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u));
                    w1[j] = (int) (((l[j] >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u));
                }
                const float sc0 = (float) w[it].s0, sc4 = (float) w[it].s4, d = w[it].d;
                const int h0 = it * 16 + t + (t & 4), h1 = h0 + 4;   // ((8 it + 4 h + c) 2 + q: nvcc 12 folds that form to 2 h here)
#pragma unroll
                for (int e = 0; e < EB; ++e) {
                    if (e >= ne) break;
                    const int b0 = e * NH + h0, b1 = e * NH + h1;
                    const int4 y0 = reinterpret_cast<const int4*>(s_q)[b0], y1 = reinterpret_cast<const int4*>(s_q)[b1];
                    int a0 = STRATA_DP4A(w0[3], y0.w, STRATA_DP4A(w0[2], y0.z, STRATA_DP4A(w0[1], y0.y, STRATA_DP4A(w0[0], y0.x, 0))));
                    int a1 = STRATA_DP4A(w1[3], y1.w, STRATA_DP4A(w1[2], y1.z, STRATA_DP4A(w1[1], y1.y, STRATA_DP4A(w1[0], y1.x, 0))));
                    a0 -= s_b[b0] << 5;
                    a1 -= s_b[b1] << 5;
                    s[e] += d * (s_d[b0] * ((float) a0 * sc0) + s_d[b1] * ((float) a1 * sc4));
                }
            }
#pragma unroll
            for (int e = 0; e < EB; ++e) {
                if (e >= ne) break;
                float v = s[e];
#pragma unroll
                for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (t == 0) out[(size_t) ent[eb + e] * n_embd + r] = v;
            }
        }
    }
}

// the Q6_K gate / up product (16 lanes a row, two blocks at a time)
template<int NW, int EB>
__global__ void __launch_bounds__(NW * 32) p40_gu_q6_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent,
                                                            const block_q8_1* __restrict__ x, int n_ff, float* __restrict__ o0, float* __restrict__ o1) {
    constexpr int NT = NW * 32, W = 16, RB = NT / W, NB = kGeoN / 256, ROW = NB * 210, NH = kGeoN / 16, IT = NB * 8 / W;
    STRATA_SHARED_ALIGN16(int32_t, s_q, EB * NH * 4);
    __shared__ float s_d[EB * NH];
    __shared__ int s_b[EB * NH];
    const int tid = threadIdx.x, t = tid % W, sub = tid / W, r = blockIdx.x * RB + sub;
    const int h = (t >> 2) & 1, c = (t >> 1) & 1, q = t & 1, ng = *n_groups;
    bool first = true;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* row = (const uint8_t*) grp_ptr[g] + (size_t) r * ROW + (size_t) (t >> 3) * 210;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int eb = e0; eb < e1; eb += EB) {
            P40Q6 w;
            p40_q6_load(row, h, c, q, w);
            const int ne = e1 - eb < EB ? e1 - eb : EB;
            if (!first) __syncthreads();
            first = false;
            for (int i = tid; i < ne * NH; i += NT) {
                const int hh = i % NH;
                const block_q8_1* xb = x + (size_t) ent[eb + i / NH] * (kGeoN / 32) + (hh >> 1);
                const int* s = reinterpret_cast<const int*>(xb->qs) + 4 * (hh & 1);
                int4 v; v.x = s[0]; v.y = s[1]; v.z = s[2]; v.w = s[3];
                s_d[i] = __low2float(xb->ds);
                reinterpret_cast<int4*>(s_q)[i] = v;
                s_b[i] = STRATA_DP4A(v.x, 0x01010101, STRATA_DP4A(v.y, 0x01010101, STRATA_DP4A(v.z, 0x01010101, STRATA_DP4A(v.w, 0x01010101, 0))));
            }
            __syncthreads();
            float s[EB];
#pragma unroll
            for (int e = 0; e < EB; ++e) s[e] = 0.0f;
#pragma unroll
            for (int it = 0; it < IT; ++it) {
                P40Q6 n = w;
                if (it + 1 < IT) p40_q6_load(row + (it + 1) * 420, h, c, q, n);
                const int al = (int) (reinterpret_cast<uintptr_t>(row + it * 420) & 15);
                uint32_t l[4], m[4];
                p40_q6_take(w.v[0], al, l);
                p40_q6_take(w.v[1], al, m);
                int w0[4], w1[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t vh = m[j] >> (2 * c);
                    w0[j] = (int) ((l[j] & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u));
                    w1[j] = (int) (((l[j] >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u));
                }
                const float sc0 = (float) w.s0, sc4 = (float) w.s4, d = w.d;
                const int h0 = it * 32 + (t & 8) + t + (t & 4), h1 = h0 + 4;   // 16 pieces a block: 8 h + 2 c + q, + 4 for the high nibbles
#pragma unroll
                for (int e = 0; e < EB; ++e) {
                    if (e >= ne) break;
                    const int b0 = e * NH + h0, b1 = e * NH + h1;
                    const int4 y0 = reinterpret_cast<const int4*>(s_q)[b0], y1 = reinterpret_cast<const int4*>(s_q)[b1];
                    int a0 = STRATA_DP4A(w0[3], y0.w, STRATA_DP4A(w0[2], y0.z, STRATA_DP4A(w0[1], y0.y, STRATA_DP4A(w0[0], y0.x, 0))));
                    int a1 = STRATA_DP4A(w1[3], y1.w, STRATA_DP4A(w1[2], y1.z, STRATA_DP4A(w1[1], y1.y, STRATA_DP4A(w1[0], y1.x, 0))));
                    a0 -= s_b[b0] << 5;
                    a1 -= s_b[b1] << 5;
                    s[e] += d * (s_d[b0] * ((float) a0 * sc0) + s_d[b1] * ((float) a1 * sc4));
                }
                w = n;
            }
#pragma unroll
            for (int e = 0; e < EB; ++e) {
                if (e >= ne) break;
                float v = s[e];
#pragma unroll
                for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (t == 0) (r >= n_ff ? o1 : o0)[(size_t) (eb + e) * n_ff + (r >= n_ff ? r - n_ff : r)] = v;
            }
        }
    }
}

// false: not this shape or type (sm61_grp_kernel takes it).  gy: the launch's group rows, 8 for a one-row window (an expert has one entry there)
inline bool p40_expert_on() {
    static const bool on = [] {
        // settings-1311-env-to-toml: the p40_expert setting (was SAGUARO_P40_EXPERT)
        const bool yes = ::strata::core::kernel_switches().p40_expert;
        if (yes) std::fprintf(stderr, "saguaro p40-expert: the grouped expert kernel's Qwen4 Q5_K / Q6_K gate / up and Q6_K down on the fewer-waits register kernels where the sm_61 and shape guards allow (the p40_expert setting off turns it off)\n");
        return yes;
    }();
    return on;
}
template<int T, bool GU>
bool p40_expert_launch(unsigned gy, cudaStream_t s, const unsigned long long* gp, const int32_t* gs, const int32_t* ng, const int32_t* ent,
                       const block_q8_1* x, const NativeExpertLayout& L, float* o0, float* o1) {
    if (!p40_expert_on()) return false;
    if constexpr (GU && T == 13) {
        const dim3 g((unsigned) (2 * L.n_ff) / 8, gy);
        if (gy <= 8) p40_gu_q5_kernel<4, 1><<<g, 128, 0, s>>>(gp, gs, ng, ent, x, (int) L.n_ff, o0, o1);
        else p40_gu_q5_kernel<4, 4><<<g, 128, 0, s>>>(gp, gs, ng, ent, x, (int) L.n_ff, o0, o1);
        return true;
    } else if constexpr (GU && T == 14) {
        if (gy <= 8) p40_gu_q6_kernel<4, 1><<<dim3((unsigned) (2 * L.n_ff) / 8, gy), 128, 0, s>>>(gp, gs, ng, ent, x, (int) L.n_ff, o0, o1);
        else p40_gu_q6_kernel<4, 4><<<dim3((unsigned) (2 * L.n_ff) / 8, gy), 128, 0, s>>>(gp, gs, ng, ent, x, (int) L.n_ff, o0, o1);
        return true;
    } else if constexpr (!GU && T == 14) {
        const dim3 g((unsigned) L.n_embd / 32, gy);
        if (gy <= 8) p40_down_q6_kernel<8, 1><<<g, 256, 0, s>>>(gp, gs, ng, ent, x, L.down_off, (int) L.n_embd, o0);
        else p40_down_q6_kernel<8, 4><<<g, 256, 0, s>>>(gp, gs, ng, ent, x, L.down_off, (int) L.n_embd, o0);
        return true;
    } else {
        return false;
    }
}
