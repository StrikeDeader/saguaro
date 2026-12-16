// SAGUARO_SM61_EXPERT_GRP=1 (on by default on sm_61 since 1.3.10, the sm_61 defaults table; =0 drops it): the
// Qwen4 experts' gate/up and down products for Q4_K, Q5_K, Q6_K and Q8_0 on a P40 - and, with the opt-in second gate
// SAGUARO_SM61_EXPERT_GRP_SM75=1 (off by default), on a T4 (compute capability 7.5, where dp4a is native too).
// RB rows of an expert are copied to shared memory with 16-byte loads, W lanes work on each row.  A lane takes 16 weights
// of one scale group at a time: four dp4a into one int32, then one float conversion and one scale.  The activation sums
// that Q6_K's -32 offset and the mins of Q4_K and Q5_K need are computed once per token, when the activations are staged
// (Q8_0 needs neither: one scale per 32 weights, no activation sums).
// Not row_dot's summation tree: the same terms, rounded in another order, so answers are not token-identical.
// The copies assume that the expert's base pointer and down_off are 16-byte aligned.
//
// Ported to 1.3.10 from the issue #16 proposal (the reporter's patch; NOTICE.md carries the credit).  The kernel, its
// tiling and its dp4a chains are the proposal's.  What the port adds, per the plan:
//   - the alignment the proposal flagged as assumed and unchecked: sm61_grp_launch declines a down_off that is not
//     16-byte aligned (the fall-through is the current kernel's), and the kernel checks each group's base itself -
//     the bases arrive in a device-side plan array (verify.cpp's arena, remote_experts' and peer_experts' d_meta_),
//     which no caller keeps a host copy of, so that half of the check cannot be a launch-time fall-through: an
//     unaligned base copies the rows byte at a time instead - the same bytes into the same shared memory, never the
//     fast path in practice, every placement this tree has rounding expert slots to 256 bytes.
//   - the sm_61 gate (the plan's scope): compute capability 6.1 only, per device and cached; off on HIP builds.
//     The opt-in second gate SAGUARO_SM61_EXPERT_GRP_SM75=1 (sm61_expert_grp_sm75_on, default off) also admits
//     compute capability 7.5 - the Tesla T4, where dp4a is native - and with SAGUARO_SM61_EXPERT_GRP=1 the grouped
//     kernel then takes the covered calls ahead of the other sm_75 expert paths (sm61_grp_precedence); without the
//     second switch nothing changes on any card.
//   - the Q4_K instance (T == 12), so UD-Q4_K_XL's 24 Q4_K gate/up layers join the 17 Q5_K ones (issue-16-comment1's
//     table: 41/41 gate/up, its downs Q6_K + Q5_K already covered): the proposal's Q5_K branch without the fifth
//     bit - Q4_K and Q5_K share the qs packing (a byte's low nibble the value, its high nibble the value 32 on, as
//     vec_dot_q4_K_q8_1's and S27<12>'s indexing has it) and the 12-byte scale/min format k_scale_min decodes.
//     The reporter's second patch version (issue #16 comment 2) carries their own Q4_K, instruction for instruction
//     this one's; only its static_assert differs, this tree's pinning the exact dm / scales / qs offsets.
//   - the Q8_0 instance (T == 8) from that second version: the 34-byte blocks read with funnel shifts, one scale per
//     32 weights and no activation sums (the T != 8 guard on s_b), with the 64-bit shift form of the Q6_K branch
//     instead of __funnelshift_r - a CUDA-only intrinsic the HIP build does not have (5d990bee00) - and the alignment
//     check and fallback above applying to it unchanged.  UD-Q6_K's Q8_0 layer and a Q8_0 quant's experts join.
//   - the engine log line when the switch is read on (the sweep's "took effect" pattern, sm61_q8rows1_env's).
// Compiled only for the Qwen4 geo (the include site's #if SAGUARO_KGEO_QWEN4), and sm61_grp_launch only takes the
// shape the guard below names: n_embd 2048, n_ff 512, no tail.  The parity test is sm61_expert_grp_parity.cpp.
template<int T> inline constexpr int kSm61GrpBlk = T == 8 ? 8 * 34 : T == 14 ? 210 : T == 12 ? 144 : 176;   // bytes per 256 weights
// GU: the gate rows then the up rows, input x[ent[e]]; otherwise the down rows, input x[e], output out[ent[e]]
static_assert(sizeof(block_q8_1) == 36 && offsetof(block_q8_1, qs) == 4, "q8_1");
template<int T, bool GU, int W, int RB>
__global__ void __launch_bounds__(W * RB) sm61_grp_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent,
                                                        const block_q8_1* __restrict__ x, NativeExpertLayout L, float* __restrict__ o0,
                                                        float* __restrict__ o1) {
    constexpr int NIN = GU ? kGeoN : kGeoFF, NT = W * RB, NB = NIN / 256, BB = kSm61GrpBlk<T>, ROW = NB * BB, WQ = ROW * RB / 16, NH = NIN / 16;
    static_assert(ROW * RB % 16 == 0 && NH <= NT, "sm61_grp: row window");
    STRATA_SHARED_ALIGN16(uint32_t, s_w, WQ * 4);
    STRATA_SHARED_ALIGN16(int32_t, s_q, NH * 4);
    __shared__ float s_d[NH];
    __shared__ int s_b[NH];
    const int tid = threadIdx.x, t = tid % W, sub = tid / W;
    const int r0 = blockIdx.x * RB, r = r0 + sub;
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* src = (const uint8_t*) grp_ptr[g] + (GU ? 0 : L.down_off) + (size_t) r0 * ROW;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (g != (int) blockIdx.y) __syncthreads();
        // the proposal's 16-byte copies, with the alignment it assumed checked (the port): down_off and r0 * ROW are
        // 16-byte multiples here, so this tests the group's base
        const bool al = (((size_t) src) & 15u) == 0;
        if (al) {
            for (int i = tid; i < WQ; i += NT) reinterpret_cast<uint4*>(s_w)[i] = __ldg(reinterpret_cast<const uint4*>(src) + i);
        } else {
            for (int i = tid; i < WQ * 16; i += NT) reinterpret_cast<uint8_t*>(s_w)[i] = ((const uint8_t*) src)[i];
        }
        for (int e = e0; e < e1; ++e) {
            if (e != e0) __syncthreads();
            if (tid < NH) {
                const block_q8_1* xb = x + (GU ? (size_t) ent[e] : (size_t) e) * (NIN / 32) + (tid >> 1);
                const int* p = reinterpret_cast<const int*>(xb->qs) + 4 * (tid & 1);
                int4 v; v.x = p[0]; v.y = p[1]; v.z = p[2]; v.w = p[3];
                s_d[tid] = __low2float(xb->ds);
                reinterpret_cast<int4*>(s_q)[tid] = v;
                if constexpr (T != 8) s_b[tid] = STRATA_DP4A(v.x, 0x01010101, STRATA_DP4A(v.y, 0x01010101, STRATA_DP4A(v.z, 0x01010101, STRATA_DP4A(v.w, 0x01010101, 0))));
            }
            __syncthreads();
            float s = 0.0f;
#pragma unroll
            for (int k = t; k < NB * 8; k += W) {
                const int kb = k >> 3, bo = sub * ROW + kb * BB;
                const uint8_t* bb = reinterpret_cast<const uint8_t*>(s_w) + bo;
                if constexpr (T == 14) {
                    static_assert(sizeof(block_q6_K) == 210 && offsetof(block_q6_K, ql) == 0 && offsetof(block_q6_K, qh) == 128 && offsetof(block_q6_K, scales) == 192 && offsetof(block_q6_K, d) == 208, "q6_K");
                    const int h = (k >> 2) & 1, c = (k >> 1) & 1, q = k & 1, odd = (bo & 2) << 3;
                    const uint32_t* base = s_w + (bo >> 2);
                    const uint32_t *lp = base + 16 * h + 8 * c + 4 * q, *hp = base + 32 + 8 * h + 4 * q;
                    const int h0 = (kb * 8 + 4 * h + c) * 2 + q, h1 = h0 + 4;
                    const int4 y0 = reinterpret_cast<const int4*>(s_q)[h0], y1 = reinterpret_cast<const int4*>(s_q)[h1];
                    const int u0[4] = { y0.x, y0.y, y0.z, y0.w }, u1[4] = { y1.x, y1.y, y1.z, y1.w };
                    uint32_t l = lp[0], m = hp[0];
                    int a0 = 0, a1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t l1 = lp[j + 1], m1 = hp[j + 1];
                        // 64-bit shifts, not __funnelshift_r (a CUDA-only intrinsic): the HIP build compiles this
                        // source too (s2_expert_grouped.cu's load_x_chunk does the same); odd is 0 or 16, < 32.
                        const uint32_t vl = (uint32_t) ((((unsigned long long) l1 << 32) | l) >> odd);
                        const uint32_t vh = (uint32_t) ((((unsigned long long) m1 << 32) | m) >> odd) >> (2 * c);
                        l = l1; m = m1;
                        a0 = STRATA_DP4A((int) ((vl & 0x0F0F0F0Fu) | ((vh << 4) & 0x30303030u)), u0[j], a0);
                        a1 = STRATA_DP4A((int) (((vl >> 4) & 0x0F0F0F0Fu) | (vh & 0x30303030u)), u1[j], a1);
                    }
                    a0 -= s_b[h0] << 5;
                    a1 -= s_b[h1] << 5;
                    const int8_t* sc = reinterpret_cast<const int8_t*>(bb) + 192 + 8 * h + 2 * c + q;
                    s += __half2float(*reinterpret_cast<const __half*>(bb + 208)) *
                         (s_d[h0] * ((float) a0 * (float) sc[0]) + s_d[h1] * ((float) a1 * (float) sc[4]));
                } else if constexpr (T == 8) {
                    // 32 weights, one scale; the blocks are 34 bytes, so every second one starts in the middle of a word
                    static_assert(sizeof(block_q8_0) == 34 && offsetof(block_q8_0, qs) == 2, "q8_0");
                    const int o = bo + 34 * (k & 7), odd = ((o + 2) & 2) << 3;
                    const uint32_t* lp = s_w + ((o + 2) >> 2);
                    const int4 y0 = reinterpret_cast<const int4*>(s_q)[2 * k], y1 = reinterpret_cast<const int4*>(s_q)[2 * k + 1];
                    const int u[8] = { y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w };
                    uint32_t l = lp[0];
                    int a = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        // the last word of an aligned block is not followed by one of its own: its upper half is not used (shift 0)
                        const uint32_t l1 = j == 7 && !odd ? 0u : lp[j + 1];
                        // 64-bit shifts, not __funnelshift_r (a CUDA-only intrinsic): the HIP build compiles this
                        // source too (the Q6_K branch above, s2_expert_grouped.cu's load_x_chunk); odd is 0 or 16, < 32.
                        const uint32_t vw = (uint32_t) ((((unsigned long long) l1 << 32) | l) >> odd);
                        a = STRATA_DP4A((int) vw, u[j], a);
                        l = l1;
                    }
                    s += __half2float(*reinterpret_cast<const __half*>(reinterpret_cast<const uint8_t*>(s_w) + o)) * s_d[2 * k] * (float) a;
                } else if constexpr (T == 12) {
                    static_assert(sizeof(block_q4_K) == 144 && offsetof(block_q4_K, dm) == 0 && offsetof(block_q4_K, scales) == 4 && offsetof(block_q4_K, qs) == 16, "q4_K");
                    const block_q4_K* b = reinterpret_cast<const block_q4_K*>(bb);
                    const int p = (k >> 1) & 3, q = k & 1;
                    const uint4 l = reinterpret_cast<const uint4*>(b->qs)[2 * p + q];
                    const uint32_t lv[4] = { l.x, l.y, l.z, l.w };
                    const int h0 = (kb * 8 + 2 * p) * 2 + q, h1 = h0 + 2;
                    const int4 y0 = reinterpret_cast<const int4*>(s_q)[h0], y1 = reinterpret_cast<const int4*>(s_q)[h1];
                    const int u0[4] = { y0.x, y0.y, y0.z, y0.w }, u1[4] = { y1.x, y1.y, y1.z, y1.w };
                    int a0 = 0, a1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        a0 = STRATA_DP4A((int) (lv[j] & 0x0F0F0F0Fu), u0[j], a0);
                        a1 = STRATA_DP4A((int) ((lv[j] >> 4) & 0x0F0F0F0Fu), u1[j], a1);
                    }
                    uint16_t aux[2];
                    k_scale_min(b->scales, 2 * p, aux);
                    const float2 dm = __half22float2(b->dm);
                    const float d0 = s_d[h0], d1 = s_d[h1];
                    s += dm.x * (d0 * ((float) a0 * (float) (aux[0] & 255)) + d1 * ((float) a1 * (float) (aux[0] >> 8))) -
                         dm.y * (d0 * ((float) s_b[h0] * (float) (aux[1] & 255)) + d1 * ((float) s_b[h1] * (float) (aux[1] >> 8)));
                } else {
                    static_assert(T == 13, "sm61_grp: the Q5_K branch");
                    static_assert(sizeof(block_q5_K) == 176 && offsetof(block_q5_K, qs) % 16 == 0 && offsetof(block_q5_K, qh) % 16 == 0, "q5_K");
                    const block_q5_K* b = reinterpret_cast<const block_q5_K*>(bb);
                    const int p = (k >> 1) & 3, q = k & 1;
                    const uint4 l = reinterpret_cast<const uint4*>(b->qs)[2 * p + q], m = reinterpret_cast<const uint4*>(b->qh)[q];
                    const uint32_t lv[4] = { l.x, l.y, l.z, l.w }, mv[4] = { m.x, m.y, m.z, m.w };
                    const int h0 = (kb * 8 + 2 * p) * 2 + q, h1 = h0 + 2;
                    const int4 y0 = reinterpret_cast<const int4*>(s_q)[h0], y1 = reinterpret_cast<const int4*>(s_q)[h1];
                    const int u0[4] = { y0.x, y0.y, y0.z, y0.w }, u1[4] = { y1.x, y1.y, y1.z, y1.w };
                    int a0 = 0, a1 = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t vh = mv[j] >> (2 * p);
                        a0 = STRATA_DP4A((int) ((lv[j] & 0x0F0F0F0Fu) | ((vh << 4) & 0x10101010u)), u0[j], a0);
                        a1 = STRATA_DP4A((int) (((lv[j] >> 4) & 0x0F0F0F0Fu) | ((vh << 3) & 0x10101010u)), u1[j], a1);
                    }
                    uint16_t aux[2];
                    k_scale_min(b->scales, 2 * p, aux);
                    const float2 dm = __half22float2(b->dm);
                    const float d0 = s_d[h0], d1 = s_d[h1];
                    s += dm.x * (d0 * ((float) a0 * (float) (aux[0] & 255)) + d1 * ((float) a1 * (float) (aux[0] >> 8))) -
                         dm.y * (d0 * ((float) s_b[h0] * (float) (aux[1] & 255)) + d1 * ((float) s_b[h1] * (float) (aux[1] >> 8)));
                }
            }
#pragma unroll
            for (int o = W / 2; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (t == 0) {
                if constexpr (GU) (r >= L.n_ff ? o1 : o0)[(size_t) e * L.n_ff + (r >= L.n_ff ? r - L.n_ff : r)] = s;
                else o0[(size_t) ent[e] * L.n_embd + r] = s;
            }
        }
    }
}

inline bool sm61_expert_grp_on() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_SM61_EXPERT_GRP");
        const bool yes = v != nullptr && v[0] == '1';
        if (yes) std::fprintf(stderr, "saguaro sm61-expert-grp: Qwen4 Q4_K/Q5_K/Q6_K/Q8_0 expert products on the grouped dp4a kernel where the sm_61 and shape guards allow (SAGUARO_SM61_EXPERT_GRP=1)\n");
        return yes;
    }();
    return on;
}
// SAGUARO_SM61_EXPERT_GRP_SM75=1 (off by default): the second card's gate - dp4a is native on compute capability
// 7.5 (Turing, the Tesla T4) too, so with SAGUARO_SM61_EXPERT_GRP=1 the kernel also runs there.  Without it nothing
// changes on any card: cc 7.5 stays out of sm61_grp_cc_ok, and on a P40 (6.1) the switch is inert (the precedence
// below is the 7.5 card's).
inline bool sm61_expert_grp_sm75_on() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_SM61_EXPERT_GRP_SM75");
        const bool yes = v != nullptr && v[0] == '1';
        if (yes) std::fprintf(stderr, "saguaro sm61-expert-grp-sm75: the grouped dp4a expert kernel also takes a compute capability 7.5 card (T4), where dp4a is native - with SAGUARO_SM61_EXPERT_GRP=1 it takes the covered Qwen4 calls ahead of the other sm_75 expert paths (SAGUARO_SM61_EXPERT_GRP_SM75=1)\n");
        return yes;
    }();
    return on;
}
// The card's class, per device and cached (the gu_swiglu_on shape): 0 unknown, 1 no, 2 cc 6.1, 3 cc 7.5 with
// SAGUARO_SM61_EXPERT_GRP_SM75=1.  The switch is read once per process, so the answer cannot change under the cache.
inline int sm61_grp_dev_class() {
#if defined(__HIPCC__)
    return 1;
#else
    static int per_dev[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 1; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        const bool c61 = ok && maj == 6 && mnr == 1;
        const bool c75 = ok && maj == 7 && mnr == 5 && sm61_expert_grp_sm75_on();
        per_dev[dev] = c61 ? 2 : c75 ? 3 : 1;
    }
    return per_dev[dev];
#endif
}
inline bool sm61_grp_cc_ok() {   // the plan's scope: a second sm_61 expert kernel (gu_swiglu_on's per-device shape)
    return sm61_grp_dev_class() >= 2;   // 6.1, or 7.5 with SAGUARO_SM61_EXPERT_GRP_SM75=1
}
// The plan's precedence: with SAGUARO_SM61_EXPERT_GRP=1 and SAGUARO_SM61_EXPERT_GRP_SM75=1 both on, on a 7.5 card
// the grouped kernel takes the calls it covers - the Qwen4 2048 / 512 shape with Q4_K / Q5_K / Q6_K / Q8_0 in both
// halves, the launch's own alignment - ahead of the expert paths that would otherwise win there: the SAGUARO_SM75_EXPERT_MMA
// branch (opt-in), KQL (kql_bits' Turing default) and SAGUARO_EXPERT_V2K (the sm_75 table's row), plus the fused
// SwiGLU's; native_expert_grouped's branches check sm61_grp_precedence and yield, so the card A/B measures the
// kernel against the T4 stack.  The T4 defaults table itself is unchanged.  A P40 (6.1) keeps today's precedence
// whatever this switch says, and a layout with a type the kernel has no branch for in either half (Q5_1 7 among
// them) keeps the paths below - the predicate is true only where the launch takes the whole call.  HIP never takes
// it (sm61_grp_dev_class is 1 there).
inline bool sm61_grp_precedence(const NativeExpertLayout& L) {
    if (!sm61_expert_grp_on() || !sm61_expert_grp_sm75_on()) return false;
    if (sm61_grp_dev_class() != 3) return false;
    if (L.n_embd != kGeoN || L.n_ff != kGeoFF || L.tail_off || kGeoN != 2048) return false;
    const bool gu = L.gu_type == 8 || L.gu_type == 12 || L.gu_type == 13 || L.gu_type == 14;
    const bool dn = L.d_type == 8 || L.d_type == 12 || L.d_type == 13 || L.d_type == 14;
    return gu && dn && L.down_off % 16 == 0;
}
template<int T, bool GU>
bool sm61_grp_launch(unsigned gy, cudaStream_t s, const unsigned long long* gp, const int32_t* gs, const int32_t* ng, const int32_t* ent,
                     const block_q8_1* x, const NativeExpertLayout& L, float* o0, float* o1) {
    if (!sm61_expert_grp_on() || L.n_embd != kGeoN || L.n_ff != kGeoFF || L.tail_off || kGeoN != 2048) return false;
    if (!sm61_grp_cc_ok() || L.down_off % 16 != 0) return false;   // the host's half of the alignment: fall through
    constexpr int W = GU ? 16 : 8, RB = GU ? 16 : 32;
    const unsigned rows = (unsigned) (GU ? 2 * L.n_ff : L.n_embd);
    sm61_grp_kernel<T, GU, W, RB><<<dim3(rows / RB, gy), W * RB, 0, s>>>(gp, gs, ng, ent, x, L, o0, o1);
    return true;
}