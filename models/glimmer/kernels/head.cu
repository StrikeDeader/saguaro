// models/glimmer/kernels/head.cu - the head's CUDA / HIP backend: ONE source for nvcc (sm_75+)
// and hipcc (wave32), running the same body as the CPU backend (glimmer_linear_body.inc): the GEMV
// dot (dot_f32_act / dot_q81_act - the very functions glimmer_linear.cu's gemv runs) and the
// epilogue (head_epilogue) are the body's GLM_LINEAR_DEVICE functions, so a row's bits and an
// element's op order are one body's on every backend - held to the goldens' 1e-5 bar, not to the
// bit: the compilers' FMA contraction and the host / device tanh can differ in the last bit, and
// the on-card parity check against the goldens is what decides.  What is per backend is the launch
// shape: one thread per (row, shard output) with the whole weight row's dot in that thread's order
// (the correctness-first shape, glimmer_linear.cu's precedent; the MMQ / registry pass for the reads
// is a later job), rows 1..16 launch at once and the reads chunk into <=8-row launches, as gemv's do.
//
// Pointer space: device pointers throughout (the window included - the head writes the runtime's
// LogitsWindow where it lives), as glimmer_linear.cu's gemv.
#include "head.hpp"

#include "saguaro/kernels/glimmer_linear_body.inc"

#include <cuda_runtime.h>

#include <cmath>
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

constexpr int64_t kThreads = 256;   ///< one thread per output element of the GEMV kernels

// A launch or sync failure throws, naming the entry and carrying the CUDA error string: what to do
// about a failed launch is the caller's call, not the library's (the review's nit 8).
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

void sync(const char* what, void* stream) {
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess)
            throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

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

/// One thread per (row, shard output): the body's dot and the body's epilogue, the shard's logits
/// into the window's cell 0 of the row.
__global__ void head_kernel(int type, const uint8_t* w, const float* x, float* win, int64_t n_in,
                            int64_t vocab, int64_t width, int64_t vocab_off, int64_t vocab_len,
                            float logit_scale, float softcap, float inv_cap, int64_t rows,
                            int64_t wrow_bytes) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * vocab_len) return;
    const int64_t r = gid / vocab_len, o = gid % vocab_len;
    const detail::GL_ACC s = detail::dot_f32_act(type, w + (size_t) o * (size_t) wrow_bytes, n_in,
                                                 x + (size_t) r * (size_t) n_in);
    win[((size_t) r * (size_t) width) * (size_t) vocab + (size_t) vocab_off + (size_t) o] =
        detail::head_epilogue((float) s, logit_scale, softcap, inv_cap);
}

__global__ void head_q_kernel(int type, const uint8_t* w, const uint8_t* xq, float* win, int64_t n_in,
                              int64_t vocab, int64_t width, int64_t vocab_off, int64_t vocab_len,
                              float logit_scale, float softcap, float inv_cap, int64_t rows,
                              int64_t wrow_bytes, int64_t xq_row_bytes) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * vocab_len) return;
    const int64_t r = gid / vocab_len, o = gid % vocab_len;
    const detail::GL_ACC s = detail::dot_q81_act(type, w + (size_t) o * (size_t) wrow_bytes, n_in,
                                                 xq + (size_t) r * (size_t) xq_row_bytes);
    win[((size_t) r * (size_t) width) * (size_t) vocab + (size_t) vocab_off + (size_t) o] =
        detail::head_epilogue((float) s, logit_scale, softcap, inv_cap);
}

/// rows 1..16 (decode, verify) go in one launch; the reads (more rows) chunk into launches of at
/// most 8 rows, as linear.cu's gemv does.
int64_t row_chunk(int64_t rows) { return rows <= 16 ? rows : 8; }

}  // namespace

void head(int type, const void* w, const float* x, float* win, int64_t n_in, int64_t vocab,
          int64_t rows, int64_t width, int64_t vocab_off, int64_t vocab_len, float logit_scale,
          float softcap, void* stream) {
    require(type, n_in);
    require_shard(vocab, width, vocab_off, vocab_len);
    if (rows <= 0) return;
    const int64_t wr = (int64_t) weight_bytes(type, n_in, 1);
    const float inv_cap = head_inv_cap(softcap);
    for (int64_t r0 = 0; r0 < rows; r0 += row_chunk(rows)) {
        const int64_t rc = rows - r0 < row_chunk(rows) ? rows - r0 : row_chunk(rows);
        const int64_t n = rc * vocab_len;
        const int blocks = (int) ((n + kThreads - 1) / kThreads);
        head_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
            type, (const uint8_t*) w, x + (size_t) r0 * (size_t) n_in,
            win + (size_t) r0 * (size_t) width * (size_t) vocab, n_in, vocab, width, vocab_off,
            vocab_len, logit_scale, softcap, inv_cap, rc, wr);
        check("glimmer::kernels::head");
        sync("glimmer::kernels::head", stream);
    }
}

void head_q(int type, const void* w, const void* xq, float* win, int64_t n_in, int64_t vocab,
            int64_t rows, int64_t width, int64_t vocab_off, int64_t vocab_len, float logit_scale,
            float softcap, void* stream) {
    require(type, n_in);
    require_shard(vocab, width, vocab_off, vocab_len);
    if (rows <= 0) return;
    const int64_t wr = (int64_t) weight_bytes(type, n_in, 1);
    const int64_t xr = (int64_t) q8_1_row_bytes(n_in);
    const float inv_cap = head_inv_cap(softcap);
    for (int64_t r0 = 0; r0 < rows; r0 += row_chunk(rows)) {
        const int64_t rc = rows - r0 < row_chunk(rows) ? rows - r0 : row_chunk(rows);
        const int64_t n = rc * vocab_len;
        const int blocks = (int) ((n + kThreads - 1) / kThreads);
        head_q_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
            type, (const uint8_t*) w, (const uint8_t*) xq + (size_t) r0 * (size_t) xr,
            win + (size_t) r0 * (size_t) width * (size_t) vocab, n_in, vocab, width, vocab_off,
            vocab_len, logit_scale, softcap, inv_cap, rc, wr, xr);
        check("glimmer::kernels::head_q");
        sync("glimmer::kernels::head_q", stream);
    }
}

}  // namespace glimmer::kernels
