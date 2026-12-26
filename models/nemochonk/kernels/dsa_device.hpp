// models/nemochonk/kernels/dsa_device.hpp - the DSA library's device entry points (kernels/dsa.cu): CUDA and HIP
// from one source.  Only a build with a backend on includes this; the CPU build links kernels/dsa.cpp alone.
//
// The kernels run the arithmetic kernels/dsa.hpp pins (layer_norm and score_f32 verbatim, score_i8's int32 block
// sums with __dp4a in place of the multiplies), so what the CPU test checks is what the card runs.  The streams
// are the caller's; nothing here allocates.
#pragma once

#include <cuda_runtime.h>

#include "nemochonk/kernels/dsa.hpp"

namespace nemochonk::dsa {

// The pick kernel's block: its shared counts are sized by it, so no launcher passes more threads.
inline constexpr int kTopkBlock = 1024;

// The kernels themselves (kernels/dsa.cu defines them; the launchers below are their only callers in a device
// build, and the family's CPU test drives them one thread at a time through tests/device/cuda_runtime.h).
__global__ void layer_norm_kernel(const float* x, const float* w, const float* b, int n, float eps, int rows,
                                  float* y);
__global__ void index_score_f32_kernel(const float* iq, const float* ik, const float* iw, int n0, int T, int n,
                                       int heads, int dim, float* out);
__global__ void index_score_i8_kernel(const float* iq, const float* iw, const std::int8_t* kcode,
                                      const float* kscale, int n0, int T, int n, int heads, int dim, float* out);
__global__ void topk_kernel(const float* score, long long stride, int n0, int T, int topk, int* out, float* margin);

// rows rows of n values, each LayerNorm'd (w, b) - the indexer's q norm over the chunk's x and its k norm over
// the keys.
void layer_norm_device(const float* x, const float* w, const float* b, int n, float eps, int rows, float* y,
                       cudaStream_t s);

// The k norm and the key store in one launch (PLAN-nc-fuse-141 item 2): a block a row, layer_norm_rows_kernel's
// own body and block_sum into shared, then quant_key over the shared row - the store's bytes are the two
// launches'.  The launcher takes the standalone norm's threads a row (128 below n of 1024, 256 at or past it),
// so any width runs; the caller gates on its own path (the f32 store keeps the standalone norm).
void layer_norm_key_store_device(const float* x, const float* w, const float* b, int n, float eps, int rows,
                                 std::int8_t* code, float* scale, cudaStream_t s);

// The (T, n) score matrix, row t's position s scored when s < n0 + t + 1 and -inf past it.  The f32 path is the
// reference; the int8 path takes the keys as the store holds them (dim codes and one scale a row) and quantizes
// each row's queries on the way in.
void index_scores_f32_device(const float* iq, const float* ik, const float* iw, int n0, int T, int n, int heads,
                             int dim, float* out, cudaStream_t s);
void index_scores_i8_device(const float* iq, const float* iw, const std::int8_t* kcode, const float* kscale, int n0,
                            int T, int n, int heads, int dim, float* out, cudaStream_t s);

// Row t's picks over its n0 + t + 1 positions, in position order, and its margin; the row's tail past the picks
// is left as the caller left it.
void topk_device(const float* score, long long stride, int n0, int T, int topk, int* out, float* margin,
                 cudaStream_t s);

}  // namespace nemochonk::dsa