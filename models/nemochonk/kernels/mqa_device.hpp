// models/nemochonk/kernels/mqa_device.hpp - the MQA library's device entry points (kernels/mqa.cu): CUDA and HIP
// from one source.  Only a build with a backend on includes this; the CPU build links kernels/mqa.cpp alone.
//
// The kernels run the arithmetic kernels/mqa.hpp pins (head_partial's phases in the same order, head_merge's
// combine verbatim), so what the CPU test checks is what the card runs.  The streams are the caller's; nothing
// here allocates - the workspace is the caller's (mqa.hpp's ws_layout sizes it).
#pragma once

#include <cuda_runtime.h>

#include "nemochonk/kernels/mqa.hpp"

namespace nemochonk::mqa {

// The kernels' block is mqa.hpp's kMqaBlock (the shared header: the shape table and the tests read it too).

// The kernels themselves (kernels/mqa.cu defines them; the launchers below are their only callers in a device
// build, and the family's CPU test drives them one thread at a time through tests/device/cuda_runtime.h).
__global__ void mqa_gather_kernel(const std::int8_t* code, long long code_stride, const float* scale,
                                  long long scale_stride, const int* picks, long long picks_stride, const int* np,
                                  int dim, int np_max, float* gathered);
__global__ void mqa_attn_kernel(const float* q, const float* gathered, const int* np, int heads, int dim, float scale,
                                int splits, int np_max, double* partials, double* scratch);
__global__ void mqa_merge_kernel(const double* partials, int splits, int heads, int dim, float* out);

// One tile's rows gathered from the int8 store by their picks: block a row, its threads over the row's picked
// positions, dequant_kv_token per row.  `gathered` is ws_layout's first section (np_max * 2 * dim floats a row).
void mqa_gather_device(const std::int8_t* code, long long code_stride, const float* scale, long long scale_stride,
                       const int* picks, long long picks_stride, const int* np, int tile, int dim, int np_max,
                       float* gathered, cudaStream_t s);

// The (row, head, split) partials: block (row, head, split), head_partial's phases over its threads, the
// partial written where mqa.hpp's layout puts it.  `q` is the tile's first row's (rows, heads * dim).
void mqa_attn_device(const float* q, const float* gathered, const int* np, int tile, int heads, int dim, float scale,
                     int splits, int np_max, double* partials, double* scratch, cudaStream_t s);

// The partials merged into the tile's out (rows, heads * dim): block (row, head), head_merge's combine.
void mqa_merge_device(const double* partials, int tile, int splits, int heads, int dim, float* out, cudaStream_t s);

}  // namespace nemochonk::mqa
