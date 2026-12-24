// models/nemochonk/kernels/gdp_chunk_body.inc - the chunked WY prefill's math in ONE body, shared by the
// CPU backend (gdp_chunk_cpu.cpp), the CUDA/HIP FP32 FMA kernels and the tests: every function here is
// portable C++ (the NC_DEVICE macro gdp_body.inc defines makes it a device function under nvcc / hipcc
// and a plain inline under g++), so a chunk's op order is the same source on every backend that runs
// the Fma tier.  The tensor-core tiers stage the same quantities through FP16 (FP32-level, not these
// bits - the plan's bars) and carry their own fragment code in gdp_chunk.cu.
//
// Included exactly once per translation unit, AFTER gdp_body.inc (its NC_DEVICE macro), after
// gdp_chunk.hpp.  Not a header on its own.
//
// The recurrence is gdp_step's (gdp_body.inc's gdp_step_col) regrouped per chunk - see gdp_chunk.hpp's
// derivation.  Float math throughout; every decay factor is exp(c_later - c_earlier) <= 1 (the cumsum
// c is inclusive and non-increasing for a real gate, gg <= 0), so nothing here overflows.

#include <cmath>

// The chunk's inclusive cumsum: c[t] = sum_{s <= t} gg[s], f32 serial.  gg strides by ggstride between
// tokens (the (T, rows, h) layout's rows*h at one (row, head)).
NC_DEVICE void gdp_chunk_cumsum(const float* gg, int64_t ggstride, float* c, int64_t n) {
    float acc = 0.0f;
    for (int64_t t = 0; t < n; ++t) {
        acc += gg[t * ggstride];
        c[t] = acc;
    }
}

// One f32 dot, ascending (the op order every backend's dots share).
NC_DEVICE float gdp_chunk_dot(const float* a, const float* b, int64_t d) {
    float s = 0.0f;
    for (int64_t i = 0; i < d; ++i) s += a[i] * b[i];
    return s;
}

// The chunk's A tile entry (the solve's strict lower part): A[m][m'] = beta_m exp(c_t - c_t') (k_m . k_m'),
// m' < m.  The fold's order is part of the contract (beta * dec first, then the dot).
NC_DEVICE float gdp_chunk_a_entry(float dot, float dec, float beta) { return (beta * dec) * dot; }

// The chunk's P tile entry (the output sum): P[t][m] = exp(c_t - c_t(m)) (q_t . k_m), t(m) <= t.
NC_DEVICE float gdp_chunk_p_entry(float dot, float dec) { return dec * dot; }

// One (row, head, chunk)'s A and P tiles, serial over the entries - the CPU backend's builder; the FMA
// tier's kkt kernel parallelises the entries but calls these same per-entry formulas, so the tiles agree
// to the ulp.  A / P are the caller's tiles (row stride `at` = r * kGdpChunkCH, the uniform workspace
// stride); c the cumsum; k / q / beta the chunk's rows at their strides (gdp_chunk.hpp's layouts, at
// one (row, head), chunk start t0 folded into the bases); n the chunk's token count (the tail: n < CH).
NC_DEVICE void gdp_chunk_build_ap(float* A, float* P, const float* c, const float* kbase, int64_t ktok,
                                  int64_t kup, const float* qbase, int64_t qt, const float* betabase,
                                  int64_t bt, int64_t bpu, int64_t at, int64_t d, int64_t r, int64_t n) {
    const int64_t M = r * n;
    for (int64_t m = 0; m < M; ++m) {
        const int64_t t = m / r, u_ = m % r;
        const float* km = kbase + t * ktok + u_ * kup;
        const float bm = betabase[t * bt + u_ * bpu];
        for (int64_t mp = 0; mp < m; ++mp) {
            const int64_t t2 = mp / r, u2 = mp % r;
            const float dec = expf(c[t] - c[t2]);
            A[m * at + mp] = gdp_chunk_a_entry(gdp_chunk_dot(km, kbase + t2 * ktok + u2 * kup, d), dec, bm);
        }
    }
    for (int64_t t = 0; t < n; ++t) {
        const float* qt_ = qbase + t * qt;
        // m < (t+1)*r keeps t2 <= t: the readout's own range, and every P decay factor stays exp(<= 0)
        // (a t2 > t entry would exponentiate a POSITIVE difference - the strict-upper half is never read)
        for (int64_t m = 0; m < (t + 1) * r; ++m) {
            const int64_t t2 = m / r, u2 = m % r;
            const float dec = expf(c[t] - c[t2]);
            P[t * at + m] = gdp_chunk_p_entry(gdp_chunk_dot(qt_, kbase + t2 * ktok + u2 * kup, d), dec);
        }
    }
}

// T = (I + A)^{-1} by forward substitution, column by column: T[t][i] = (t == i) - sum_{k < t} A[t][k]
// T[k][i] (A strictly lower, row stride `at`; T written at the same stride).  The DeltaProduct form's
// explicit inverse - the sm_75 tier runs dlt = T (beta (v - decayed u)) as matmuls instead of the serial
// solve below; the CPU test pins the two forms equal.  O(M^3 / 6): the reference, not the kernel's path.
NC_DEVICE void gdp_chunk_tri_inv(const float* A, int64_t at, int64_t M, float* T) {
    for (int64_t i = 0; i < M; ++i) {
        for (int64_t t = i; t < M; ++t) {
            float s = 0.0f;
            for (int64_t k = i; k < t; ++k) s += A[t * at + k] * T[k * at + i];
            T[t * at + i] = (t == i ? 1.0f : 0.0f) - s;
        }
    }
}

// One (row, head, chunk)'s v-column j, end to end: the solve, the per-token readout, the state update -
// gdp_chunk.hpp's three equations.  `col` is the state column S0[:, j] (d floats, contiguous; the caller
// packs it out of the strided state and writes it back - S_end lands here in place); `dlt` the caller's
// M-float scratch; A / P / c the chunk's tiles and cumsum (row strides `at`); k / v / q / beta the
// chunk's rows at their strides; `o` the readout's base for token 0's column j (ostride between tokens);
// qdiv = sqrt(d).  The op order is the FMA kernels' too (the same source), so a column's chunks agree
// between the CPU backend and the device's Fma tier to the ulp.
NC_DEVICE void gdp_chunk_col_scan(const float* A, const float* P, const float* c, float* col, float* dlt,
                                  const float* kbase, int64_t ktok, int64_t kup, const float* vbase,
                                  int64_t vt, int64_t vu, const float* qbase, int64_t qt,
                                  const float* betabase, int64_t bt, int64_t bpu, float* o, int64_t ostride,
                                  int64_t at, int64_t d, int64_t r, int64_t n, float qdiv) {
    const int64_t M = r * n;
    // the solve: dlt_m = beta_m (v_m - exp(c_t) u_m) - sum_{m' < m} A[m][m'] dlt_m',  u_m = k_m . S0[:, j]
    for (int64_t m = 0; m < M; ++m) {
        const int64_t t = m / r, u_ = m % r;
        const float um = gdp_chunk_dot(kbase + t * ktok + u_ * kup, col, d);
        const float ex = expf(c[t]);
        float dv = betabase[t * bt + u_ * bpu] * (vbase[t * vt + u_ * vu] - ex * um);
        for (int64_t mp = 0; mp < m; ++mp) dv -= A[m * at + mp] * dlt[mp];
        dlt[m] = dv;
    }
    // the readout: o_t = (exp(c_t) (q_t . S0) + sum_{m: t(m) <= t} P[t][m] dlt_m) / sqrt(d)
    for (int64_t t = 0; t < n; ++t) {
        const float* qt_ = qbase + t * qt;
        float ov = expf(c[t]) * gdp_chunk_dot(qt_, col, d);
        const int64_t mlast = (t + 1) * r;   // the readout runs after the token's LAST update
        for (int64_t m = 0; m < mlast; ++m) ov += P[t * at + m] * dlt[m];
        o[t * ostride] = ov / qdiv;
    }
    // the state: S_end = exp(sigma) S0 + sum_m exp(sigma - c_t(m)) k_m dlt_m,  sigma = c[n-1]
    const float sg = expf(c[n - 1]);
    for (int64_t i = 0; i < d; ++i) col[i] *= sg;
    for (int64_t m = 0; m < M; ++m) {
        const int64_t t = m / r, u_ = m % r;
        const float ds = expf(c[n - 1] - c[t]) * dlt[m];
        const float* km = kbase + t * ktok + u_ * kup;
        for (int64_t i = 0; i < d; ++i) col[i] += km[i] * ds;
    }
}