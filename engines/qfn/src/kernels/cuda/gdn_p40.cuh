// src/kernels/cuda/gdn_p40.cuh - a window's recurrence (gdn_step_norm_multi_kernel) for Pascal, bit for bit.
// Included by verify_kernels.cu inside its anonymous namespace.
//
// The original waits on memory four to six times per token: k, q, v, the gate, beta and z are each read when their
// token comes, between four barriers - 3.7 us a token on a P40 for 0.5 us of arithmetic.  Here every token's inputs
// are loaded while the 64 KB of a head's state are on their way, a token costs two barriers, and the output norms run
// after the recurrence, token t by row group t % RG (they were row group 0's alone, one token after the other).
#pragma once

constexpr int GP_MAXT = 8;

template <bool ALL_OUT>
__global__ void __launch_bounds__(S * RG) gdn_step_p40(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                       const float* __restrict__ gate, const float* __restrict__ beta,
                                                       const float* __restrict__ z, const float* __restrict__ gamma,
                                                       float eps, float* __restrict__ y, int h_k, int h_v, int T,
                                                       const int32_t* __restrict__ n_keep, int t_out_begin) {
    __shared__ __align__(16) float in[GP_MAXT][RG][S];   // a token's k, q, v, z
    __shared__ float s_g[GP_MAXT], s_b[GP_MAXT];
    __shared__ float red[RG][S];
    __shared__ float wsum[GP_MAXT][S / 32];
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = ALL_OUT ? T : (n_keep ? *n_keep : T);
    if (n <= 0) return;
    float s[RPG], pre[GP_MAXT];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = ALL_OUT ? __ldg(&base[r * row_stride]) : base[r * row_stride];
    const float* src = rg == 0 ? hbuf + qk + qh * S + col : rg == 1 ? hbuf + qh * S + col
                     : rg == 2 ? hbuf + 2 * qk + head * S + col : z + head * S + col;
    const size_t src_stride = rg == 3 ? (size_t) value_dim : (size_t) C;
#pragma unroll
    for (int t = 0; t < GP_MAXT; ++t) pre[t] = t < n ? src[t * src_stride] : 0.0f;
    const float gam = gamma[col];
    float gv = 0.0f, bv = 0.0f;
    if (rg == 0 && col < n) { gv = gate[(size_t) col * h_v + head]; bv = beta[(size_t) col * h_v + head]; }
#pragma unroll
    for (int t = 0; t < GP_MAXT; ++t) in[t][rg][col] = pre[t];
    if (rg == 0 && col < n) { s_g[col] = __expf(gv); s_b[col] = bv; }
    float oc[GP_MAXT / RG];
#pragma unroll
    for (int k = 0; k < GP_MAXT / RG; ++k) oc[k] = 0.0f;
    for (int t = 0; t < n; ++t) {
        __syncthreads();
        if (t > 0 && rg == ((t - 1) & (RG - 1)))
            oc[(t - 1) / RG] = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
        const float* sk = &in[t][0][rg * RPG];
        const float* sq = &in[t][1][rg * RPG];
        float kr[RPG];
#pragma unroll
        for (int r = 0; r < RPG; r += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(sk + r);
            kr[r] = k4.x; kr[r + 1] = k4.y; kr[r + 2] = k4.z; kr[r + 3] = k4.w;
        }
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], kr[r], kv);
        const float g = s_g[t];
        __syncthreads();
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (in[t][2][col] - g * kv_col) * s_b[t];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[r] * delta);
            o = fmaf(s[r], sq[r], o);
        }
        __syncthreads();
        red[rg][col] = o;
    }
    __syncthreads();
    if (rg == ((n - 1) & (RG - 1)))
        oc[(n - 1) / RG] = (red[0][col] + red[1][col] + red[2][col] + red[3][col]) * rsqrtf((float) S);
    if (!ALL_OUT && n_keep != nullptr) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
#pragma unroll
    for (int k = 0; k < GP_MAXT / RG; ++k) {
        float part = __fmul_rn(oc[k], oc[k]);
#pragma unroll
        for (int o2 = 16; o2 > 0; o2 >>= 1) part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, o2));
        if ((col & 31) == 0) wsum[k * RG + rg][col >> 5] = part;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < GP_MAXT / RG; ++k) {
        const int t = k * RG + rg;
        if (t >= n || (!ALL_OUT && t < t_out_begin)) continue;
        const float ss = wsum[t][0] + wsum[t][1] + wsum[t][2] + wsum[t][3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = in[t][3][col];
        y[(size_t) t * value_dim + head * S + col] = oc[k] * scale * gam * (1.0f / (1.0f + __expf(-zz)));
    }
}

inline bool gdn_p40_on() {   // a Pascal card, unless the gdn_p40 setting is off (was SAGUARO_GDN_P40=0)
    // env-reads-1313-settings: the setting gdn_p40 now (the old env name still applies through the
    // reader's shim); the store's default is on, the env-unset behaviour (global scope: this .cuh is
    // included inside verify_kernels.cu's namespace, which takes the header at global scope)
    static const bool asked = ::strata::core::kernel_switches().gdn_p40;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0, maj = 0;
    if (!asked || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (per_dev[dev] == 0)
        per_dev[dev] = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj == 6 ? 2 : 1;
    return per_dev[dev] == 2;
}
