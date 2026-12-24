// models/nemochonk/kernels/gdp.cu - the GDP kernels, ONE source for CUDA (nvcc) and HIP (hipcc): plain
// FP32, wave32-safe (32-thread blocks, __shfl_down_sync through the hip_compat layer on AMD), no WMMA and
// no arch-specific feature - the same body as the CPU backend (gdp_body.inc), one thread per (row, head, j)
// column of the state, no barrier anywhere in the recurrence (gdp.hpp's layout note).
//
// The launch shapes are the correctness-first ones (N0): the step kernel reads k / q / beta / decay
// straight from global (a warp's lanes share each address, so the loads broadcast; the state column and
// v are coalesced along j) - staging k / q in shared and tuning the block shapes is N0.11's gfx1201 pass.
#include "nemochonk/kernels/gdp.hpp"

#include "gdp_body.inc"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace nemochonk::kernels {
namespace {

constexpr int kStepThreads = 32;   ///< one warp per (row, head, j half): wave32 on every target

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// the null stream orders every launch already; a host sync after each call is a debugging aid (NEMOCHONK_SYNC=1)
void sync(const char* what, void* stream) {
    static const bool dbg = std::getenv("NEMOCHONK_SYNC") != nullptr;
    if (stream == nullptr && dbg) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

__global__ void gdp_conv_kernel(float* conv_state, const float* x, const float* kW, float* out,
                                int64_t rows, int64_t C, int64_t dc) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * C) return;
    const int64_t row = gid / C, c = gid % C;
    float* st = conv_state + row * (dc - 1) * C + c;
    out[gid] = gdp_conv_elem(st, C, kW + c * dc, x[gid], dc);
}

__global__ void gdp_silu_kernel(float* x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = gdp_silu_f(x[i]);
}

/// One warp per row: the double sum of squares (ref.py's f64 l2) by a shuffle tree, then the scale.
__global__ void gdp_l2_kernel(float* x, int64_t cols, double eps) {
    const int64_t row = blockIdx.x;
    float* p = x + row * cols;
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) acc += (double) p[i] * (double) p[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const double den = sqrt(ssum + eps);
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) p[i] = (float) ((double) p[i] / den);
}

__global__ void gdp_beta_gate_kernel(float* beta, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) beta[i] = gdp_sigmoid_f(beta[i]);
}

__global__ void gdp_decay_prep_kernel(float* gg, const float* raw, const float* dt_bias, const float* a_log,
                                      int64_t n, int64_t h, float lo, int has_floor) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gdp_softplus_f(raw[i] + dt_bias[i % h]) * a_log[i % h];
    if (has_floor) g = fminf(fmaxf(g, lo), 0.0f);
    gg[i] = g;
}

/// One (row, head, j) column per thread; grid (rows * h, ceil(v / 32)), one warp along j.
__global__ void gdp_step_kernel(float* state, const float* q, const float* k, const float* vbuf,
                                const float* decay, const float* beta, float* o, int64_t d, int64_t h,
                                int64_t v, int64_t r, float qdiv, int64_t rows, float* ckpt,
                                int64_t slot0) {
    const int64_t bx = blockIdx.x;
    const int64_t row = bx / h, hh = bx % h;
    const int64_t j = (int64_t) blockIdx.y * kStepThreads + threadIdx.x;
    if (j >= v) return;
    const int64_t S = d * h * v;
    float* col = state + row * S + hh * v + j;
    const float* k_base = k + row * r * h * d + hh * d;
    const float* v_base = vbuf + row * r * h * v + hh * v + j;
    const float* beta_base = beta + row * r * h + hh;
    const float* q_base = q + row * h * d + hh * d;
    float* ck = nullptr;
    int64_t ck_stride = 0;
    if (ckpt != nullptr) {
        ck = ckpt + (slot0 + 1) * rows * S + row * S + hh * v + j;
        ck_stride = rows * S;
    }
    gdp_step_col(col, h * v, k_base, h * d, v_base, h * v, beta_base, h, q_base,
                 o + row * h * v + hh * v + j, d, r, gdp_decay_f(decay[row * h + hh]), qdiv, ck,
                 ck_stride);
}

/// One warp per (row, head): the gated norm over that head's v values; norm_w is (h, v), so the head's
/// weight row is norm_w + (blockIdx.x % h) * v.
__global__ void gdp_out_norm_kernel(const float* core, const float* gate, const float* norm_w, float* y,
                                    int64_t h, int64_t v, float eps) {
    const int64_t bx = blockIdx.x;
    const float* c = core + (size_t) bx * v;
    const float* g = gate + (size_t) bx * v;
    float* yp = y + (size_t) bx * v;
    double acc = 0.0;
    for (int64_t j = threadIdx.x; j < v; j += blockDim.x) {
        const float z = gdp_z_elem(c[j], g[j]);
        acc += (double) z * (double) z;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float mean = (float) (ssum / (double) v);
    const float inv = 1.0f / sqrtf(mean + eps);
    const float* w = norm_w + (size_t) (bx % h) * v;
    for (int64_t j = threadIdx.x; j < v; j += blockDim.x) yp[j] = gdp_norm_elem(gdp_z_elem(c[j], g[j]), inv, w[j]);
}

// --------------------------------------------------------------------------------------------- the fused
// decode chain (R2 of ref/UPSTREAM-nemochonk.md; the API's contract and the bit-identity rule are
// gdp.hpp's fused section).  The fused prep's block runs one row's w positions in order - the conv
// state slides inside the block, so the positions stay sequential exactly as the caller's per-position
// gdp_conv_step loop had them - and each position's L2 is one warp with gdp_l2_kernel's own stride-32
// double sum and shuffle tree (the tree's lane-0 sum broadcast with a shuffle instead of the single-
// warp block's shared slot: the same double, the same division).
constexpr int kPrepThreads = 256;   ///< the fused prep's block: 8 warps, the L2 rows walked 8 at a time

__global__ void gdp_prep_fused_kernel(float* conv_state, const float* qkv, const float* kW, float* q,
                                      float* k, float* vbuf, float* beta, const float* raw,
                                      const float* dt_bias, const float* a_log, float* gg, int64_t rows,
                                      int64_t w, int64_t d, int64_t h, int64_t v, int64_t r,
                                      int64_t C, int64_t dc, double eps, float lo, int has_floor,
                                      float* win, int64_t win_slot) {
    const int64_t ri = blockIdx.x;
    const int64_t hd = h * d, rhd = r * h * d, rhv = r * h * v;
    const int64_t ce = (dc - 1) * C;
    float* cstate = conv_state + ri * ce;
    const int64_t lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int64_t nwarp = blockDim.x >> 5;
    const int64_t nrow = h + r * h;
    for (int64_t j = 0; j < w; ++j) {
        const int64_t tok = j * rows + ri;
        const float* xrow = qkv + tok * C;
        float* qrow = q + tok * hd;
        float* krow = k + tok * rhd;
        float* vrow = vbuf + tok * rhv;
        // conv + silu + the split, per channel: the conv's op order is gdp_conv_elem's, the silu the
        // same float gdp_silu_inplace stores, the split the bytes the caller's copy2d moves
        for (int64_t c = threadIdx.x; c < C; c += blockDim.x) {
            const float y = gdp_silu_f(gdp_conv_elem(cstate + c, C, kW + c * dc, xrow[c], dc));
            if (c < hd) qrow[c] = y;
            else if (c < hd + rhd) krow[c - hd] = y;
            else vrow[c - hd - rhd] = y;
        }
        __syncthreads();   // every channel of the position is written before the L2 reads them
        if (win != nullptr) {   // the position's conv state into slot j + 1's conv half (the d2d replaced)
            float* wconv = win + (size_t) (j + 1) * win_slot + (size_t) d * h * v;
            for (int64_t i = threadIdx.x; i < ce; i += blockDim.x) wconv[i] = cstate[i];
            __syncthreads();   // this copy's reads of cstate finish before the next position's conv slides it
        }
        // the L2 of one row is one warp, gdp_l2_kernel's own loop and tree
        for (int64_t hr = warp; hr < nrow; hr += nwarp) {
            float* p = hr < h ? qrow + hr * d : krow + (hr - h) * d;
            double acc = 0.0;
            for (int64_t i = lane; i < d; i += 32) acc += (double) p[i] * (double) p[i];
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            acc = __shfl_sync(0xFFFFFFFFu, acc, 0);
            const double den = sqrt(acc + eps);
            for (int64_t i = lane; i < d; i += 32) p[i] = (float) ((double) p[i] / den);
        }
        // the beta gate and the decay prep, per element the plain kernels' own expressions
        for (int64_t i = threadIdx.x; i < r * h; i += blockDim.x) {
            float* bp = beta + tok * r * h + i;
            *bp = gdp_sigmoid_f(*bp);
        }
        for (int64_t i = threadIdx.x; i < h; i += blockDim.x) {
            float g = gdp_softplus_f(raw[tok * h + i] + dt_bias[i]) * a_log[i];
            if (has_floor) g = fminf(fmaxf(g, lo), 0.0f);
            gg[tok * h + i] = g;
        }
    }
}

/// The fused step: one (row, head, j) column per thread as the plain step kernel's, but the column is
/// loaded into registers once and the row's w positions run inside (upstream's shape - the state
/// resident across the step, native_gdn.cu:55-81's and QFN's commit loop verify_kernels.cu:301-323's -
/// with this tree's own per-column op order, gdp_body.inc's gdp_step_col_s).  The window's state slot
/// and the checkpoint slots are written from the registers (the dev::d2d / gdp_step's copies replaced).
__global__ void gdp_step_fused_kernel(float* state, const float* q, const float* k, const float* vbuf,
                                      const float* decay, const float* beta, float* o, int64_t d,
                                      int64_t h, int64_t v, int64_t r, float qdiv, int64_t rows,
                                      int64_t w, float* ckpt, int64_t slot0, float* win,
                                      int64_t win_slot) {
    const int64_t bx = blockIdx.x;
    const int64_t row = bx / h, hh = bx % h;
    const int64_t j = (int64_t) blockIdx.y * kStepThreads + threadIdx.x;
    if (j >= v) return;
    const int64_t S = d * h * v;
    float* col = state + row * S + hh * v + j;
    float s[kGdpFusedD];
    NC_UNROLL
    for (int64_t i = 0; i < kGdpFusedD; ++i)
        if (i < d) s[i] = col[i * h * v];
    for (int64_t t = 0; t < w; ++t) {
        const int64_t tok = t * rows + row;
        float* ck = nullptr;
        int64_t ck_stride = 0;
        if (ckpt != nullptr) {
            ck = ckpt + (slot0 + t * r + 1) * rows * S + row * S + hh * v + j;
            ck_stride = rows * S;
        }
        float* ws = nullptr;
        if (win != nullptr) ws = win + (size_t) (t + 1) * win_slot + row * S + hh * v + j;
        gdp_step_col_s<kGdpFusedD>(s, d, r, k + tok * r * h * d + hh * d, h * d,
                                   vbuf + tok * r * h * v + hh * v + j, h * v, beta + tok * r * h + hh, h,
                                   q + tok * h * d + hh * d, o + tok * h * v + hh * v + j,
                                   gdp_decay_f(decay[tok * h + hh]), qdiv, ck, ck_stride, ws, h * v);
    }
    NC_UNROLL
    for (int64_t i = 0; i < kGdpFusedD; ++i)
        if (i < d) col[i * h * v] = s[i];
}

/// gdp_out_norm_kernel with the gate's silu inline (gdp_silu_inplace(gate) + gdp_out_norm replaced):
/// the silu'd value the plain path stores and reads back is the same float computed here.
__global__ void gdp_out_norm_silu_kernel(const float* core, const float* gate, const float* norm_w,
                                         float* y, int64_t h, int64_t v, float eps) {
    const int64_t bx = blockIdx.x;
    const float* c = core + (size_t) bx * v;
    const float* g = gate + (size_t) bx * v;
    float* yp = y + (size_t) bx * v;
    double acc = 0.0;
    for (int64_t j = threadIdx.x; j < v; j += blockDim.x) {
        const float z = gdp_z_elem(c[j], gdp_silu_f(g[j]));
        acc += (double) z * (double) z;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ double ssum;
    if (threadIdx.x == 0) ssum = acc;
    __syncthreads();
    const float mean = (float) (ssum / (double) v);
    const float inv = 1.0f / sqrtf(mean + eps);
    const float* w = norm_w + (size_t) (bx % h) * v;
    for (int64_t j = threadIdx.x; j < v; j += blockDim.x)
        yp[j] = gdp_norm_elem(gdp_z_elem(c[j], gdp_silu_f(g[j])), inv, w[j]);
}

}  // namespace

void gdp_conv_step(float* conv_state, const float* x, const float* kW, float* out, int64_t rows,
                   int64_t channels, int64_t d_conv, void* stream) {
    if (rows <= 0 || channels <= 0 || d_conv < 2) return;
    const int64_t n = rows * channels;
    const int blocks = (int) ((n + 255) / 256);
    gdp_conv_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(conv_state, x, kW, out, rows, channels,
                                                               d_conv);
    check("gdp_conv_step");
    sync("gdp_conv_step", stream);
}

void gdp_silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = (int) ((n + 255) / 256);
    gdp_silu_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, n);
    check("gdp_silu_inplace");
    sync("gdp_silu_inplace", stream);
}

void gdp_l2_norm(float* x, int64_t rows, int64_t cols, double eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    gdp_l2_kernel<<<(unsigned) rows, 32, 0, (cudaStream_t) stream>>>(x, cols, eps);
    check("gdp_l2_norm");
    sync("gdp_l2_norm", stream);
}

void gdp_beta_gate(float* beta, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = (int) ((n + 255) / 256);
    gdp_beta_gate_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(beta, n);
    check("gdp_beta_gate");
    sync("gdp_beta_gate", stream);
}

void gdp_decay_prep(float* gg, const float* raw, const float* dt_bias, const float* a_log, int64_t rows,
                    int64_t h, double lo, bool has_floor, void* stream) {
    if (rows <= 0 || h <= 0) return;
    const int64_t n = rows * h;
    const int blocks = (int) ((n + 255) / 256);
    gdp_decay_prep_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        gg, raw, dt_bias, a_log, n, h, (float) lo, has_floor ? 1 : 0);
    check("gdp_decay_prep");
    sync("gdp_decay_prep", stream);
}

void gdp_step(float* state, const float* q, const float* k, const float* v, const float* decay,
              const float* beta, float* o, const GdpShapes& s, int64_t rows, float* ckpt, int64_t slot0,
              void* stream) {
    if (rows <= 0 || s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0) return;
    if (ckpt != nullptr && slot0 < 0) return;
    const float qdiv = (float) std::sqrt((double) s.d);
    const dim3 grid((unsigned) (rows * s.h), (unsigned) ((s.v + kStepThreads - 1) / kStepThreads));
    gdp_step_kernel<<<grid, kStepThreads, 0, (cudaStream_t) stream>>>(state, q, k, v, decay, beta, o,
                                                                      s.d, s.h, s.v, s.r, qdiv, rows,
                                                                      ckpt, slot0);
    check("gdp_step");
    sync("gdp_step", stream);
}

void gdp_ckpt_save(float* dst, const float* state, int64_t rows, const GdpShapes& s, void* stream) {
    if (rows <= 0) return;
    const size_t bytes = (size_t) rows * (size_t) gdp_state_elems(s) * sizeof(float);
    cudaMemcpyAsync(dst, state, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    check("gdp_ckpt_save");
    sync("gdp_ckpt_save", stream);
}

void gdp_ckpt_restore(float* state, const float* ckpt, int64_t rows, const GdpShapes& s, void* stream) {
    gdp_ckpt_save(state, ckpt, rows, s, stream);
}

void gdp_rollback(float* state, const float* ckpts, int64_t updates, int64_t rows, const GdpShapes& s,
                  void* stream) {
    if (updates < 0 || rows <= 0) return;
    const size_t slot = (size_t) rows * (size_t) gdp_state_elems(s) * sizeof(float);
    cudaMemcpyAsync(state, ckpts + (size_t) updates * (size_t) rows * (size_t) gdp_state_elems(s), slot,
                    cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
    check("gdp_rollback");
    sync("gdp_rollback", stream);
}

void gdp_out_norm(const float* core, const float* gate, const float* norm_w, float* y, int64_t rows,
                  const GdpShapes& s, float eps, void* stream) {
    if (rows <= 0 || s.h <= 0 || s.v <= 0) return;
    gdp_out_norm_kernel<<<(unsigned) (rows * s.h), 32, 0, (cudaStream_t) stream>>>(core, gate, norm_w,
                                                                                    y, s.h, s.v, eps);
    check("gdp_out_norm");
    sync("gdp_out_norm", stream);
}

// --------------------------------------------------------------------------------------------- the fused
// decode chain's launchers (gdp.hpp's fused section: each declines, writing nothing, to a shape it does
// not cover, so the caller falls back to the plain entries)

bool gdp_prep_fused(float* conv_state, const float* qkv, const float* kW, float* q, float* k, float* v,
                    float* beta, const float* raw, const float* dt_bias, const float* a_log, float* gg,
                    const GdpShapes& s, int64_t rows, int64_t w, double eps, double lo, bool has_floor,
                    float* win, int64_t win_slot, void* stream) {
    if (rows <= 0 || w <= 0 || s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0 || s.conv < 2) return false;
    if (conv_state == nullptr || qkv == nullptr || kW == nullptr || q == nullptr || k == nullptr ||
        v == nullptr || beta == nullptr || raw == nullptr || dt_bias == nullptr || a_log == nullptr ||
        gg == nullptr)
        return false;
    if (win != nullptr && (rows != 1 || win_slot <= 0)) return false;
    const int64_t C = gdp_channels(s);
    gdp_prep_fused_kernel<<<(unsigned) rows, kPrepThreads, 0, (cudaStream_t) stream>>>(
        conv_state, qkv, kW, q, k, v, beta, raw, dt_bias, a_log, gg, rows, w, s.d, s.h, s.v, s.r, C,
        s.conv, eps, (float) lo, has_floor ? 1 : 0, win, win_slot);
    check("gdp_prep_fused");
    sync("gdp_prep_fused", stream);
    return true;
}

bool gdp_step_fused(float* state, const float* q, const float* k, const float* v, const float* decay,
                    const float* beta, float* o, const GdpShapes& s, int64_t rows, int64_t w,
                    float* ckpt, int64_t slot0, float* win, int64_t win_slot, void* stream) {
    if (rows <= 0 || w <= 0 || s.d <= 0 || s.h <= 0 || s.v <= 0 || s.r <= 0) return false;
    if (s.d > kGdpFusedD) return false;
    if (ckpt != nullptr && slot0 < 0) return false;
    if (win != nullptr && (rows != 1 || win_slot <= 0)) return false;
    const float qdiv = (float) std::sqrt((double) s.d);
    const dim3 grid((unsigned) (rows * s.h), (unsigned) ((s.v + kStepThreads - 1) / kStepThreads));
    gdp_step_fused_kernel<<<grid, kStepThreads, 0, (cudaStream_t) stream>>>(
        state, q, k, v, decay, beta, o, s.d, s.h, s.v, s.r, qdiv, rows, w, ckpt, slot0, win, win_slot);
    check("gdp_step_fused");
    sync("gdp_step_fused", stream);
    return true;
}

void gdp_out_norm_silu(const float* core, const float* gate_raw, const float* norm_w, float* y,
                       int64_t rows, const GdpShapes& s, float eps, void* stream) {
    if (rows <= 0 || s.h <= 0 || s.v <= 0) return;
    gdp_out_norm_silu_kernel<<<(unsigned) (rows * s.h), 32, 0, (cudaStream_t) stream>>>(
        core, gate_raw, norm_w, y, s.h, s.v, eps);
    check("gdp_out_norm_silu");
    sync("gdp_out_norm_silu", stream);
}

}  // namespace nemochonk::kernels