// models/glimmer/kernels/head_metal.cpp - head.hpp's entries on Metal: the shared lane's GEMV with the logit scale and the
// tanh softcap in the same kernel, into the runtime's LogitsWindow layout.
#include "glimmer/kernels/head.hpp"

#include "../../../src/kernels/metal/glimmer_gemv.hpp"
#include "../../../src/kernels/metal/launch.hpp"

namespace glimmer::kernels {
namespace {
void run(bool q, int type, const void* w, const void* x, float* win, int64_t n_in, int64_t vocab, int64_t rows, int64_t width,
         int64_t vocab_off, int64_t vocab_len, float logit_scale, float softcap, void* stream) {
    if (vocab <= 0 || width < 1 || vocab_len <= 0 || vocab_off < 0 || vocab_off + vocab_len > vocab)
        throw std::runtime_error("glimmer::kernels: the head's shard is outside the vocab, or the window width is below 1");
    float* out = const_cast<float*>(maya::kernels::metal::gpu_view(win));   // (a pinned window: its CPU address is lost writes)
    if (!out) throw std::runtime_error("glimmer::kernels: the GPU cannot reach the head's logits window");
    maya::kernels::metal::gemv_rows(q, type, w, x, out + vocab_off, n_in, vocab_len, rows, width * vocab, logit_scale, softcap, stream);
    maya::kernels::metal::sync("glimmer::kernels::head", stream);
}
}  // namespace

void head(int type, const void* w, const float* x, float* win, int64_t n_in, int64_t vocab, int64_t rows, int64_t width,
          int64_t vocab_off, int64_t vocab_len, float logit_scale, float softcap, void* stream) {
    run(false, type, w, x, win, n_in, vocab, rows, width, vocab_off, vocab_len, logit_scale, softcap, stream);
}

void head_q(int type, const void* w, const void* xq, float* win, int64_t n_in, int64_t vocab, int64_t rows, int64_t width,
            int64_t vocab_off, int64_t vocab_len, float logit_scale, float softcap, void* stream) {
    run(true, type, w, xq, win, n_in, vocab, rows, width, vocab_off, vocab_len, logit_scale, softcap, stream);
}

}  // namespace glimmer::kernels
