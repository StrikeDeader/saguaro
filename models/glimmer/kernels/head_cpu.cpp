// models/glimmer/kernels/head_cpu.cpp - the head's CPU backend: the same body as head.cu
// (glimmer_linear_body.inc - the GEMV dot and the epilogue) run as plain host loops.  This is the
// backend every test in GL0.5 runs and the one a build without CUDA / HIP gets; the API's contracts
// live in head.hpp.
//
// Numerics: a head row accumulates f32 products in the body's accumulator (GL_ACC - double by
// default) and rounds once to f32 (ref.py's mm), then ref.py's epilogue - the scale in f32, the cap's
// reciprocal in f32, the tanh in the accumulator rounded once to f32, the cap back in f32.  That is
// what the goldens' logits_head / logits_scaled / result_output seams are held to at 1e-5.
#include "head.hpp"

#include "saguaro/kernels/glimmer_linear_body.inc"

#include <stdexcept>
#include <string>

// gl0-4-shared moved the linear body's detail to maya::kernels::detail; the head's detail:: calls
// stay as the job wrote them.
namespace glimmer::kernels::detail {
using maya::kernels::detail::GL_ACC;
using maya::kernels::detail::dot_f32_act;
using maya::kernels::detail::dot_q81_act;
using maya::kernels::detail::head_epilogue;
}  // namespace glimmer::kernels::detail

namespace glimmer::kernels {
namespace {

void require(int type, int64_t n_in) {
    if (!supported(type))
        throw std::runtime_error("glimmer::kernels: unsupported ggml type " + std::to_string(type));
    if (n_in < min_n_in(type))
        throw std::runtime_error("glimmer::kernels: n_in " + std::to_string(n_in) + " below type " +
                                 std::to_string(type) + "'s minimum " + std::to_string(min_n_in(type)));
    if (n_in % 32 != 0)
        throw std::runtime_error("glimmer::kernels: n_in " + std::to_string(n_in) + " is not a multiple of 32");
}

void require_shard(int64_t vocab, int64_t width, int64_t vocab_off, int64_t vocab_len) {
    if (vocab <= 0)
        throw std::runtime_error("glimmer::kernels: vocab " + std::to_string(vocab) + " is not positive");
    if (width < 1)
        throw std::runtime_error("glimmer::kernels: window width " + std::to_string(width) + " is below 1");
    if (vocab_len <= 0 || vocab_off < 0 || vocab_off + vocab_len > vocab)
        throw std::runtime_error("glimmer::kernels: shard [" + std::to_string(vocab_off) + ", " +
                                 std::to_string(vocab_off + vocab_len) + ") is outside the vocab of " +
                                 std::to_string(vocab));
}

// One head row's dot, the body's; the shard's logits land in the window's cell 0 of the row.
template <bool quant>
void head_rows(int type, const uint8_t* w, const float* x, const uint8_t* xq, float* win, int64_t n_in,
               int64_t vocab, int64_t rows, int64_t width, int64_t vocab_off, int64_t vocab_len,
               float logit_scale, float softcap) {
    const float inv_cap = head_inv_cap(softcap);
    const std::size_t wr = weight_bytes(type, n_in, 1);
    const std::size_t xr = q8_1_row_bytes(n_in);
    for (int64_t o = 0; o < vocab_len; ++o) {
        const uint8_t* wrow = w + (std::size_t) o * wr;
        for (int64_t r = 0; r < rows; ++r) {
            const detail::GL_ACC s = quant
                                         ? detail::dot_q81_act(type, wrow, n_in, xq + (std::size_t) r * xr)
                                         : detail::dot_f32_act(type, wrow, n_in, x + (std::size_t) r * n_in);
            win[((std::size_t) r * (std::size_t) width) * (std::size_t) vocab + (std::size_t) vocab_off +
                (std::size_t) o] = detail::head_epilogue((float) s, logit_scale, softcap, inv_cap);
        }
    }
}

}  // namespace

void head(int type, const void* w, const float* x, float* win, int64_t n_in, int64_t vocab,
          int64_t rows, int64_t width, int64_t vocab_off, int64_t vocab_len, float logit_scale,
          float softcap, void* stream) {
    (void) stream;
    require(type, n_in);
    require_shard(vocab, width, vocab_off, vocab_len);
    if (rows <= 0) return;
    head_rows<false>(type, (const uint8_t*) w, x, nullptr, win, n_in, vocab, rows, width, vocab_off,
                     vocab_len, logit_scale, softcap);
}

void head_q(int type, const void* w, const void* xq, float* win, int64_t n_in, int64_t vocab,
            int64_t rows, int64_t width, int64_t vocab_off, int64_t vocab_len, float logit_scale,
            float softcap, void* stream) {
    (void) stream;
    require(type, n_in);
    require_shard(vocab, width, vocab_off, vocab_len);
    if (rows <= 0) return;
    head_rows<true>(type, (const uint8_t*) w, nullptr, (const uint8_t*) xq, win, n_in, vocab, rows,
                    width, vocab_off, vocab_len, logit_scale, softcap);
}

}  // namespace glimmer::kernels
