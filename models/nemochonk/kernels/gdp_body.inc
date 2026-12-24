// models/nemochonk/kernels/gdp_body.inc - the GDP computation in ONE body, shared by the CPU backend
// (gdp_cpu.cpp) and the CUDA/HIP kernels (gdp.cu): every function here is portable C++, and the NC_DEVICE
// macro makes it a device function under nvcc / hipcc and a plain inline under g++.  A column's op order
// is therefore the same on every backend; only the loop / reduction structure around it is per backend.
//
// Included exactly once per translation unit, after gdp.hpp.  Not a header on its own.
//
// The op order mirrors tools/nemochonk/ref.py's gdp() (itself transcribed from llama.cpp 3ea58b12's
// gated delta net): the decay is fused into the first update's contract pass, each update contracts then
// adds, and the readout runs on the state after the LAST update.  Float math throughout (the golden's
// bar absorbs ref.py's f64 intermediates); the l2 / gated-norm sums are double, as ref.py's are.

#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define NC_DEVICE __device__ __forceinline__
#define NC_UNROLL _Pragma("unroll")
#else
#define NC_DEVICE static inline
#define NC_UNROLL   // g++ knows no unroll pragma (-Wunknown-pragmas); the device compilers do
#endif

NC_DEVICE float gdp_silu_f(float x) { return x / (1.0f + expf(-x)); }

NC_DEVICE float gdp_sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

// ref.py's softplus: log1p(exp(x)) with the large-x branch, the 20 cutoff as in ggml_compute_softplus_f32
NC_DEVICE float gdp_softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(fminf(x, 20.0f))); }

NC_DEVICE float gdp_decay_f(float x) { return expf(x); }

// One channel of the causal conv: out = sum_i st[i] * w[i] + x * w[d_conv-1], then the state slides
// (drops the oldest row, appends the new input).  st strides by istride (the tap-major layout's C).
NC_DEVICE float gdp_conv_elem(float* st, int64_t istride, const float* w, float x, int64_t d_conv) {
    float acc = 0.0f;
    for (int64_t i = 0; i < d_conv - 1; ++i) acc += st[i * istride] * w[i];
    acc += x * w[d_conv - 1];   // the new input lands in the LAST tap
    for (int64_t i = 0; i < d_conv - 2; ++i) st[i * istride] = st[(i + 1) * istride];
    st[(d_conv - 2) * istride] = x;
    return acc;
}

// One (row, head, j) column of the state, end to end: decay once, r rank-1 delta updates, q readout.
//
//   col        &state[(0 * h + hh) * v + j] of the row; istride = h * v between the i's
//   k_base     &k[row][0][hh][0];  update u's key at k_base + u * kstride (kstride = h * d)
//   v_base     &v[row][0][hh][j];  update u's value at v_base + u * vstride (vstride = h * v)
//   beta_base  &beta[row][0][hh];  update u's beta at beta_base + u * bstride (bstride = h)
//   q_base     &q[row][hh][0];     o gets the readout / qdiv (qdiv = sqrt(d), the caller's 1/sqrt(d))
//   ck_base    null, or the column's slice of the checkpoint buffer at slot slot0+1, striding by
//              ck_stride = rows * d * h * v to slot slot0+2, and so on (gdp.hpp's update-count record)
NC_DEVICE void gdp_step_col(float* col, int64_t istride, const float* k_base, int64_t kstride,
                                   const float* v_base, int64_t vstride, const float* beta_base,
                                   int64_t bstride, const float* q_base, float* o, int64_t d, int64_t r,
                                   float dec, float qdiv, float* ck_base, int64_t ck_stride) {
    float sk = 0.0f;
    for (int64_t u = 0; u < r; ++u) {
        const float* k = k_base + u * kstride;
        sk = 0.0f;
        if (u == 0) {
            // the decay BEFORE the first update (ref.py's PROPERTY 5 order), fused into the contract
            for (int64_t i = 0; i < d; ++i) {
                const float s = col[i * istride] * dec;
                col[i * istride] = s;
                sk += s * k[i];
            }
        } else {
            for (int64_t i = 0; i < d; ++i) sk += col[i * istride] * k[i];
        }
        const float dlt = (v_base[u * vstride] - sk) * beta_base[u * bstride];
        for (int64_t i = 0; i < d; ++i) col[i * istride] += k[i] * dlt;
        if (ck_base != nullptr) {
            float* ck = ck_base + u * ck_stride;
            for (int64_t i = 0; i < d; ++i) ck[i * istride] = col[i * istride];
        }
    }
    float dot = 0.0f;
    for (int64_t i = 0; i < d; ++i) dot += col[i * istride] * q_base[i];
    *o = dot / qdiv;
}

// The gated norm's per-element parts.  z = core * gate (f32); the row's inv comes from the backend's
// double sum of z^2 over v: mean = (float)(sum / v), inv = 1 / sqrtf(mean + eps); y = (z * inv) * w.
NC_DEVICE float gdp_z_elem(float core, float gate) { return core * gate; }
NC_DEVICE float gdp_norm_elem(float z, float inv, float w) { return (z * inv) * w; }

// The fused step's column body (R2's port): the SAME op order as gdp_step_col - decay fused into the
// first update's contract pass, each update contracts then adds, the readout on the state after the
// LAST update - but the column lives in the caller's storage s[0..D) (registers on device, where the
// loops unroll over D and the i < d guards keep the indices constant) instead of round-tripping global
// memory between the passes.  Two additions over gdp_step_col, both pure copies of the column's
// post-update values (the bytes the plain path's dev::d2d / gdp_step_col's ckpt copy would write):
// the per-update checkpoint slots (ck_base, striding by ck_stride exactly as gdp_step_col's) and the
// verify window's state slot (win_base, written once after the last update, before the readout).
// s holds d <= D values; the caller loads and stores the column around this call.
template <int64_t D>
NC_DEVICE void gdp_step_col_s(float (&s)[D], int64_t d, int64_t r, const float* k_base, int64_t kstride,
                              const float* v_base, int64_t vstride, const float* beta_base,
                              int64_t bstride, const float* q_base, float* o, float dec, float qdiv,
                              float* ck_base, int64_t ck_stride, float* win_base, int64_t istride) {
    float sk = 0.0f;
    for (int64_t u = 0; u < r; ++u) {
        const float* k = k_base + u * kstride;
        sk = 0.0f;
        if (u == 0) {
            // the decay BEFORE the first update (ref.py's PROPERTY 5 order), fused into the contract
            NC_UNROLL
            for (int64_t i = 0; i < D; ++i)
                if (i < d) {
                    const float t = s[i] * dec;
                    s[i] = t;
                    sk += t * k[i];
                }
        } else {
            NC_UNROLL
            for (int64_t i = 0; i < D; ++i)
                if (i < d) sk += s[i] * k[i];
        }
        const float dlt = (v_base[u * vstride] - sk) * beta_base[u * bstride];
        NC_UNROLL
        for (int64_t i = 0; i < D; ++i)
            if (i < d) s[i] += k[i] * dlt;
        if (ck_base != nullptr) {
            float* ck = ck_base + u * ck_stride;
            NC_UNROLL
            for (int64_t i = 0; i < D; ++i)
                if (i < d) ck[i * istride] = s[i];
        }
    }
    if (win_base != nullptr) {
        NC_UNROLL
        for (int64_t i = 0; i < D; ++i)
            if (i < d) win_base[i * istride] = s[i];
    }
    float dot = 0.0f;
    NC_UNROLL
    for (int64_t i = 0; i < D; ++i)
        if (i < d) dot += s[i] * q_base[i];
    *o = dot / qdiv;
}