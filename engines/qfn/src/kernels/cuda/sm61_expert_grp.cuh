// SAGUARO_SM61_EXPERT_GRP=1 (on by default on sm_61 since 1.3.10, the sm_61 defaults table; =0 drops it): the
// Qwen4 experts' gate/up and down products for Q4_K, Q5_K, Q6_K and Q8_0 on a P40 - and, with the opt-in second gate
// SAGUARO_SM61_EXPERT_GRP_SM75=1 (off by default), on a T4 (compute capability 7.5, where dp4a is native too).
// RB rows of an expert are copied to shared memory with 16-byte loads, W lanes work on each row, and the entry's
// q8_1 activation blocks are staged to shared memory once per token.  The product is row_dot's tree, bit for bit:
// Fmt<T>::dot - the very function the per-entry kernels (native_gu_kernel / native_down_kernel) call - runs on the
// staged bytes, one call at a time, lane t taking row_dot's lane-strided calls k = t, t + 32, ... through P = 32 / W
// accumulator streams (the row_dot_subw pattern: the streams combine as warp_sum's xor 16 and xor 8 do, then the
// xor W/2 .. 1 follows), so every output equals the per-entry kernel's to the bit and the answers are token-identical
// to SAGUARO_SM61_EXPERT_GRP=0's.  What the grouping buys is the memory: the weight rows are read from global once
// per group pass - every entry of the group reads them from shared - and the activations once per token, instead of
// the per-entry kernels' re-reads of both per (row, entry).
// The copies assume that the expert's base pointer and down_off are 16-byte aligned.
//
// Ported to 1.3.10 from the issue #16 proposal (the reporter's patch; NOTICE.md carries the credit).  The staging,
// the tiling, the launch gates and the alignment check are the port's / the proposal's.  What 1.4 changed (PLAN-
// sm61-q5k-q6k-experts, Ken 12-20 "we do want a Q5_K/Q6_K expert kernel for the P40"): the accumulation order.
// The reporter's kernel summed the same terms in another order - a lane took 16 weights of one scale group at a
// time, four dp4a into one int32, the activation sums Q6_K's -32 offset and the K-quants' mins need staged per
// token - which is why its answers were not token-identical (the parity test's 3e-2 bound, the reporter's 932-
// question tie).  This tree's kernel runs row_dot's own calls (Fmt<T>::dot, the per-entry kernels' own dots - the
// Q4_K / Q8_0 instances the port carried as separate branches are those dots themselves now) and row_dot's
// summation tree on the staged bytes instead; src/kernels/cpu/sm61_grp_exact_test.cpp compares the two bit for
// bit, per type, on random blocks.  The port's additions all stand:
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
    using F = Fmt<T>;
    static_assert(W == 8 || W == 16, "sm61_grp: 8 or 16 lanes a row (row_dot_subw's streams)");
    static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q5_K) == 176 && sizeof(block_q6_K) == 210 && sizeof(block_q8_0) == 34,
                  "sm61_grp: the block sizes kSm61GrpBlk takes");
    constexpr int NIN = GU ? kGeoN : kGeoFF, NT = W * RB, NB = NIN / 256, BB = kSm61GrpBlk<T>, ROW = NB * BB,
                  WQ = ROW * RB / 16, NACT = NIN / 32, K = (NIN / F::qk) * F::ipb, P = 32 / W;
    static_assert(ROW * RB % 16 == 0 && NACT <= NT && K % 32 == 0, "sm61_grp: row window");
    STRATA_SHARED_ALIGN16(uint32_t, s_w, WQ * 4);
    STRATA_SHARED_ALIGN16(uint32_t, s_xw, NACT * 9);   // the entry's q8_1 blocks: 36 bytes = 9 words (block_q8_1's
                                                       // copy assignment is deleted - the half2 union member - so the
                                                       // staging copies words; 4-byte alignment holds: 36 = 4 * 9)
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
            if (tid < NACT) {
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(x + (GU ? (size_t) ent[e] : (size_t) e) * NACT + tid);
                uint32_t* dw = s_xw + tid * 9;
#pragma unroll
                for (int i = 0; i < 9; ++i) dw[i] = xw[i];
            }
            __syncthreads();
            // row_dot's tree (row_dot + row_dot_subw, iq_kernels.cu): lane t's P streams of the calls
            // k = k0 + W v + t in ascending k0, F::dot on the staged bytes - the same call, the same argument
            // values, the same order the per-entry kernel's row_dot makes - then the streams combined as warp_sum's
            // xor 16 and xor 8 do, and the xor W/2 .. 1 below.  __fadd_rn at the combine keeps the tree's own adds
            // out of any contraction, as row_dot_subw's does.
            float p[P];
#pragma unroll
            for (int v = 0; v < P; ++v) p[v] = 0.0f;
#pragma unroll
            for (int v = 0; v < P; ++v) {
#pragma unroll
                for (int k0 = 0; k0 < K; k0 += 32) {
                    const int k = k0 + W * v + t;
                    if (k0 + W * v + W <= K || k < K) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        p[v] += F::dot(reinterpret_cast<const uint8_t*>(s_w) + (size_t) sub * ROW,
                                       reinterpret_cast<const block_q8_1*>(s_xw) + kbx * (F::qk / 32), kbx, iqs);
                    }
                }
            }
            float s;
            if constexpr (W == 16) s = __fadd_rn(p[0], p[1]);
            else s = __fadd_rn(__fadd_rn(p[0], p[2]), __fadd_rn(p[1], p[3]));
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
        if (yes) std::fprintf(stderr, "saguaro sm61-expert-grp: Qwen4 Q4_K/Q5_K/Q6_K/Q8_0 expert products on the grouped dp4a kernel - row_dot's own summation tree on the staged rows, token-identical to the switch off - where the sm_61 and shape guards allow (SAGUARO_SM61_EXPERT_GRP=1)\n");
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
#include "expert_p40.cuh"
template<int T, bool GU>
bool sm61_grp_launch(unsigned gy, cudaStream_t s, const unsigned long long* gp, const int32_t* gs, const int32_t* ng, const int32_t* ent,
                     const block_q8_1* x, const NativeExpertLayout& L, float* o0, float* o1) {
    if (!sm61_expert_grp_on() || L.n_embd != kGeoN || L.n_ff != kGeoFF || L.tail_off || kGeoN != 2048) return false;
    if (!sm61_grp_cc_ok() || L.down_off % 16 != 0) return false;   // the host's half of the alignment: fall through
    // the p40_expert setting (on by default again - D-063, issue #34; PLAN-sm61-q5k-q6k-experts made it opt-in):
    // on, the three combos it covers
    // take the pre-1.4 grouped kernel's values - the reporter's order, NOT row_dot's tree - with fewer waits
    if (sm61_grp_dev_class() != 3 && p40_expert_launch<T, GU>(gy, s, gp, gs, ng, ent, x, L, o0, o1)) return true;
    constexpr int W = GU ? 16 : 8, RB = GU ? 16 : 32;
    const unsigned rows = (unsigned) (GU ? 2 * L.n_ff : L.n_embd);
    sm61_grp_kernel<T, GU, W, RB><<<dim3(rows / RB, gy), W * RB, 0, s>>>(gp, gs, ng, ent, x, L, o0, o1);
    return true;
}