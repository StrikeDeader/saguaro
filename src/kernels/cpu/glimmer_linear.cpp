// src/kernels/cpu/glimmer_linear.cpp - the linear layers' CPU backend: the same per-element body as
// src/kernels/cuda/glimmer_linear.cu (glimmer_linear_body.inc) run as plain host loops.  This is the
// backend every CPU test runs and the one a build without CUDA / HIP gets; the API's contracts live in
// glimmer_linear.hpp.  It moved here from models/glimmer/kernels/linear_cpu.cpp (GL0.4 as delivered) with
// the five shared rows; src/kernels/glimmer_linear_parity.cpp holds it bitwise against the frozen
// family-local version it moved from.
//
// Numerics: a GEMV row accumulates f32 products in double and rounds once to f32, and a norm follows
// ggml-cpu's order - a double sum of f32 squares, an f32 mean and scale, then f32 (x * scale) * w.  That
// is ref.py's mm and rms_norm, and it is what the goldens are held to at 1e-5.
#include "saguaro/kernels/glimmer_linear.hpp"

#include <string>

#include "saguaro/kernels/glimmer_linear_body.inc"

#include <cmath>
#include <stdexcept>
#include <vector>

// CPU backend entry points live in maya::kernels::cpu (kernel-names-143);
// glimmer_linear.hpp forwards maya::kernels::* to them when this library is
// the one linked.  No kernel code below changes with the namespace move.
namespace maya::kernels::cpu {
namespace {

void require(int type, int64_t n_in) {
    if (!supported(type))
        throw std::runtime_error("maya::kernels: unsupported ggml type " + std::to_string(type));
    if (n_in < min_n_in(type))
        throw std::runtime_error("maya::kernels: n_in " + std::to_string(n_in) + " below type " +
                                 std::to_string(type) + "'s minimum " + std::to_string(min_n_in(type)));
    if (n_in % 32 != 0)
        throw std::runtime_error("maya::kernels: n_in " + std::to_string(n_in) + " is not a multiple of 32");
}

// One norm row: the double sum of f32 squares, then f32 (x * scale) * w.  Returned is the scale, so a
// fused caller can keep the row's scale without recomputing it.
float norm_row(const float* x, float* y, const float* w, float eps, int64_t n) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const float scale = detail::rms_scale(detail::rms_mean(ss, n), eps);
    for (int64_t i = 0; i < n; ++i)
        y[i] = detail::rms_elem(x[i], scale, w ? w[i] : 1.0f);
    return scale;
}

}  // namespace

void gemv_q_reserve(void*) {}

void quantize_q8_1(const float* x, void* xq, int64_t n_in, int64_t rows, void* stream) {
    (void) stream;
    if (rows <= 0 || n_in <= 0 || n_in % 32 != 0) return;
    detail::Q81Block* out = (detail::Q81Block*) xq;
    const int64_t nb = n_in / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const float* src = x + (size_t) r * (size_t) n_in;
        detail::Q81Block* dst = out + (size_t) r * (size_t) nb;
        for (int64_t b = 0; b < nb; ++b) detail::quantize_q81_block(src + b * 32, dst + b);
    }
}

void gemv(int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t rows,
           void* stream) {
    (void) stream;
    require(type, n_in);
    if (rows <= 0) return;
    const std::size_t wr = weight_bytes(type, n_in, 1);
    std::vector<float> wrow((size_t) n_in);
    const uint8_t* wp = (const uint8_t*) w;
    for (int64_t o = 0; o < n_out; ++o) {
        detail::dequant_row(type, wp + (std::size_t) o * wr, wrow.data(), n_in);
        for (int64_t r = 0; r < rows; ++r) {
            const float* xr = x + (size_t) r * (size_t) n_in;
            double s = 0.0;
            for (int64_t k = 0; k < n_in; ++k) s += (double) wrow[(std::size_t) k] * (double) xr[k];
            y[(size_t) r * (size_t) n_out + (size_t) o] = (float) s;
        }
    }
}

void gemv_q(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out,
            int64_t rows, void* stream) {
    (void) stream;
    require(type, n_in);
    if (rows <= 0) return;
    const std::size_t wr = weight_bytes(type, n_in, 1);
    const std::size_t xr = q8_1_row_bytes(n_in);
    std::vector<float> wrow((size_t) n_in), xa(32);
    const uint8_t* wp = (const uint8_t*) w;
    const uint8_t* xp = (const uint8_t*) xq;
    for (int64_t o = 0; o < n_out; ++o) {
        detail::dequant_row(type, wp + (size_t) o * wr, wrow.data(), n_in);
        for (int64_t r = 0; r < rows; ++r) {
            const detail::Q81Block* col = (const detail::Q81Block*) (xp + (size_t) r * xr);
            double s = 0.0;
            for (int64_t b = 0; b < n_in / 32; ++b) {
                detail::q81_expand(col + b, xa.data());
                for (int j = 0; j < 32; ++j) s += (double) wrow[(size_t) (b * 32 + j)] * (double) xa[(std::size_t) j];
            }
            y[(size_t) r * (size_t) n_out + (std::size_t) o] = (float) s;
        }
    }
}

void qkv_gate(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
              const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v, int64_t n_in,
              int64_t n_q, int64_t n_gate, int64_t n_k, int64_t n_v, int64_t rows, void* stream) {
    require(type, n_in);
    quantize_q8_1(x, xq, n_in, rows, stream);
    gemv_q(type, wq, xq, y_q, n_in, n_q, rows, stream);
    gemv_q(type, w_gate, xq, y_gate, n_in, n_gate, rows, stream);
    gemv_q(type, wk, xq, y_k, n_in, n_k, rows, stream);
    gemv_q(type, wv, xq, y_v, n_in, n_v, rows, stream);
}

void silu_mul(const float* gate, const float* up, float* act, int64_t n, void* stream) {
    (void) stream;
    for (int64_t i = 0; i < n; ++i) act[i] = detail::silu_f(gate[i]) * up[i];
}

void swiglu(const float* gate, const float* up, float* act, void* actq, int64_t n, int64_t rows,
             void* stream) {
    silu_mul(gate, up, act, rows * n, stream);
    if (actq != nullptr) quantize_q8_1(act, actq, n, rows, stream);
}

void rms_norm(const float* x, const float* w, float eps, int64_t n, int64_t rows, float* y, void* stream) {
    (void) stream;
    if (rows <= 0 || n <= 0) return;
    for (int64_t r = 0; r < rows; ++r)
        norm_row(x + (size_t) r * (size_t) n, y + (size_t) r * (size_t) n, w, eps, n);
}

void sandwich(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
              float eps, float* res_out, float* pre, void* preq, int64_t n, int64_t rows, void* stream) {
    (void) stream;
    if (rows <= 0 || n <= 0) return;
    std::vector<float> pa((size_t) n);
    for (int64_t r = 0; r < rows; ++r) {
        const float* yr = y + (size_t) r * (size_t) n;
        const float* xr = xin + (size_t) r * (size_t) n;
        float* rr = res_out + (size_t) r * (size_t) n;
        float* pr = pre + (size_t) r * (size_t) n;
        norm_row(yr, pa.data(), post_w, eps_post, n);
        for (int64_t i = 0; i < n; ++i) rr[i] = pa[(size_t) i] + xr[i];
        norm_row(rr, pr, pre_w, eps, n);
    }
    if (preq != nullptr) quantize_q8_1(pre, preq, n, rows, stream);
}

void embd_norm(int type, const void* w, const std::int32_t* tokens, float eps, int64_t n_embd,
               int64_t n_tokens, float* out, void* stream) {
    (void) stream;
    require(type, n_embd);
    if (n_tokens <= 0) return;
    const std::size_t wr = weight_bytes(type, n_embd, 1);
    std::vector<float> row((size_t) n_embd);
    const uint8_t* wp = (const uint8_t*) w;
    for (int64_t t = 0; t < n_tokens; ++t) {
        detail::dequant_row(type, wp + (size_t) tokens[t] * wr, row.data(), n_embd);
        norm_row(row.data(), out + (size_t) t * (size_t) n_embd, nullptr, eps, n_embd);
    }
}

// ---- GL0.10: per-token INT8 activations.  The CPU backend is the reference: quantize_act_i8 applies
// engines/qfn's quantise_act rule (dp4a_mmq.hpp's: the f32 scale amax / 127, the codes dividing it in
// double, rint-even, clamped) per row, and the entries below walk the same weight blocks the GPU's dot4
// tile does - the integer types' code products are exact int32 and the per-sub-block combine is
// dp4a_mmq.hpp's fmaf expression in the same order, so mmq_i8 is gemv_q_i8's values bit for bit here
// and on the GPU's per-thread kernel.  The other supported types run the dequant path: the weight row
// dequantised, the activation expanded code * scale, the products accumulated in double ascending k -
// gl0-4's gemv_q arithmetic on the per-token form.

void quantize_act_i8(const float* x, void* xq, int64_t n_in, int64_t rows, void* stream) {
    (void) stream;
    if (rows <= 0 || n_in <= 0 || n_in % 32 != 0) return;
    const std::size_t xr = act_i8_row_bytes(n_in);
    uint8_t* out = (uint8_t*) xq;
    for (int64_t r = 0; r < rows; ++r)
        detail::act_i8_quant_row(x + (size_t) r * (size_t) n_in, n_in, out + (size_t) r * xr);
}

void gemv_q_i8(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out,
               int64_t rows, void* stream) {
    (void) stream;
    require(type, n_in);
    if (rows <= 0) return;
    const std::size_t wr = weight_bytes(type, n_in, 1);
    const std::size_t xr = act_i8_row_bytes(n_in);
    const uint8_t* wp = (const uint8_t*) w;
    const uint8_t* xp = (const uint8_t*) xq;
    if (act_int8_types(type)) {
        const int64_t be = detail::block_elems(type), bb = detail::block_bytes(type);
        for (int64_t o = 0; o < n_out; ++o) {
            const uint8_t* wrow = wp + (std::size_t) o * wr;
            for (int64_t r = 0; r < rows; ++r) {
                const uint8_t* xrow = xp + (size_t) r * xr;
                const float d_row = detail::act_i8_read_scale(xrow + n_in);
                float acc = 0.0f;
                for (int64_t k = 0; k < n_in; k += be)
                    detail::act_dot_block(type, wrow + (k / be) * bb, (const int8_t*) xrow + k, d_row, acc);
                y[(size_t) r * (size_t) n_out + (std::size_t) o] = acc;
            }
        }
        return;
    }
    std::vector<float> wrow((size_t) n_in), xa((size_t) n_in);
    for (int64_t o = 0; o < n_out; ++o) {
        detail::dequant_row(type, wp + (std::size_t) o * wr, wrow.data(), n_in);
        for (int64_t r = 0; r < rows; ++r) {
            const uint8_t* xrow = xp + (size_t) r * xr;
            detail::act_i8_expand((const int8_t*) xrow, detail::act_i8_read_scale(xrow + n_in), xa.data(), n_in);
            double s = 0.0;
            for (int64_t k = 0; k < n_in; ++k) s += (double) wrow[(std::size_t) k] * (double) xa[(std::size_t) k];
            y[(size_t) r * (size_t) n_out + (std::size_t) o] = (float) s;
        }
    }
}

void mmq_i8(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out,
            int64_t rows, void* stream) {
    // One arithmetic on the CPU: the per-(row, output) walk gemv_q_i8 runs, which the GPU's dot4 tile
    // reproduces bit for bit and its tensor-core tiles to float rounding.
    gemv_q_i8(type, w, xq, y, n_in, n_out, rows, stream);
}

void qkv_gate_i8(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
                 const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v, int64_t n_in,
                 int64_t n_q, int64_t n_gate, int64_t n_k, int64_t n_v, int64_t rows, void* stream) {
    require(type, n_in);
    quantize_act_i8(x, xq, n_in, rows, stream);
    gemv_q_i8(type, wq, xq, y_q, n_in, n_q, rows, stream);
    gemv_q_i8(type, w_gate, xq, y_gate, n_in, n_gate, rows, stream);
    gemv_q_i8(type, wk, xq, y_k, n_in, n_k, rows, stream);
    gemv_q_i8(type, wv, xq, y_v, n_in, n_v, rows, stream);
}

void swiglu_i8(const float* gate, const float* up, float* act, void* actq, int64_t n,
               int64_t rows, void* stream) {
    silu_mul(gate, up, act, rows * n, stream);
    if (actq != nullptr) quantize_act_i8(act, actq, n, rows, stream);
}

void sandwich_i8(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
                 float eps, float* res_out, float* pre, void* preq, int64_t n, int64_t rows, void* stream) {
    (void) stream;
    if (rows <= 0 || n <= 0) return;
    std::vector<float> pa((size_t) n);
    for (int64_t r = 0; r < rows; ++r) {
        const float* yr = y + (size_t) r * (size_t) n;
        const float* xr = xin + (size_t) r * (size_t) n;
        float* rr = res_out + (size_t) r * (size_t) n;
        float* pr = pre + (size_t) r * (size_t) n;
        norm_row(yr, pa.data(), post_w, eps_post, n);
        for (int64_t i = 0; i < n; ++i) rr[i] = pa[(std::size_t) i] + xr[i];
        norm_row(rr, pr, pre_w, eps, n);
    }
    if (preq != nullptr) quantize_act_i8(pre, preq, n, rows, stream);
}

}  // namespace maya::kernels::cpu
