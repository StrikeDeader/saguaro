// models/nemochonk/kernels/mqa.cu - the NemoChonk MQA library's kernels (PLAN-nemochonk N0.6): the gather by
// the picks, the (row, head, split) partial attention and the merge, as CUDA and HIP from one source (ARCH 0's
// rule: compile-definition variants of one source tree, never an #include of a .cu).
//
// Every kernel body runs the SAME inline arithmetic the CPU test checks (kernels/mqa.hpp): head_partial's three
// phases in the same order - the scores' f64 dots, the max, the exps, the sum l, then the V columns in row
// order - and head_merge's combine verbatim, so with one thread a block (tests/device) the kernels are the CPU
// entry's own arithmetic, and with the card's block the per-row work is identical and only the two block sums'
// order differs (f64, far under every bar).  The max and the exps are per-element, so no phase's value depends
// on the thread count.
//
// Shapes: one block a picked row for the gather (its threads over the row's picks), one block a (row, head,
// split) for the partial (its threads over the split's rows; the block's two sums - m and l - reduced through
// one shared array in a fixed order, so a launch configuration is deterministic run after run), and one block
// a (row, head) for the merge (its threads over the output's columns).  The K/V the partial reads is the
// gather's f32 rows - the store itself (VRAM window or the host tier's mapped pointer, N1.4) is read only by
// the gather, by the picks' positions.
//
// Not here, and why: the tensor-core / WMMA tiles of the score and the V GEMV (the plan's "one K/V head = a
// 16-row Q tile per K row") are a tuning step, not a correctness one, and are N0.11's with the rest of the
// gfx1201 pass; what lands is the one path whose arithmetic the CPU test pins.
#include "nemochonk/kernels/mqa.hpp"
#include "nemochonk/kernels/mqa_device.hpp"

namespace nemochonk::mqa {

// ---- the gather: one block a row of the tile, its threads over the row's picked positions
__global__ void mqa_gather_kernel(const std::int8_t* code, long long code_stride, const float* scale,
                                  long long scale_stride, const int* picks, long long picks_stride, const int* np,
                                  int dim, int np_max, float* gathered) {
    const int row = blockIdx.x;
    const int n = np[row];
    float* g = gathered + (size_t) row * (size_t) np_max * 2 * (size_t) dim;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int pos = picks[(size_t) row * (size_t) picks_stride + i];
        float* gi = g + (size_t) i * 2 * (size_t) dim;
        dequant_kv_token(code + (size_t) pos * (size_t) code_stride, scale + (size_t) pos * (size_t) scale_stride,
                         dim, gi, gi + dim);
    }
}

// ---- the partial: one block a (row, head, split).  head_partial's phases over the block's threads: the scores
// (a thread a row, the dot's f64 sum in order), the max and the sum l (per-thread strided partials, one shared
// array, thread 0 combining in thread order), the exps (per element), then the V columns (a thread the columns
// of its stride, each column's row sum in order).
__global__ void mqa_attn_kernel(const float* q, const float* gathered, const int* np, int heads, int dim, float scale,
                                int splits, int np_max, double* partials, double* scratch) {
    __shared__ double red[kMqaBlock];
    const int row = blockIdx.x, h = blockIdx.y, sp = blockIdx.z;
    const int n = np[row];
    int lo = 0, hi = 0;
    split_range(n, splits, sp, &lo, &hi);
    const size_t w = (size_t) (2 + dim);
    double* part = partials + (((size_t) row * heads + h) * splits + sp) * w;
    if (hi <= lo) {   // an empty split: the merge's exp(m_j - m) is 0 there, whatever the block does with it
        part[0] = -HUGE_VAL;
        part[1] = 0.0;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) part[2 + d] = 0.0;
        return;
    }
    const int split_max = (np_max + splits - 1) / splits;
    double* sc = scratch + (((size_t) row * heads + h) * splits + sp) * (size_t) split_max;
    const float* g = gathered + (size_t) row * (size_t) np_max * 2 * (size_t) dim;
    const float* qh = q + ((size_t) row * heads + h) * dim;
    const double s64 = (double) scale;

    for (int i = lo + (int) threadIdx.x; i < hi; i += (int) blockDim.x) {
        double dot = 0.0;
        const float* kr = g + (size_t) i * 2 * (size_t) dim;
        for (int e = 0; e < dim; ++e) dot += (double) qh[e] * (double) kr[e];
        sc[i - lo] = dot * s64;
    }
    __syncthreads();

    red[threadIdx.x] = -HUGE_VAL;
    for (int i = lo + (int) threadIdx.x; i < hi; i += (int) blockDim.x)
        red[threadIdx.x] = std::fmax(red[threadIdx.x], sc[i - lo]);
    __syncthreads();
    if (threadIdx.x == 0) {
        double m = -HUGE_VAL;
        for (int t = 0; t < (int) blockDim.x; ++t) m = std::fmax(m, red[t]);
        red[0] = m;
    }
    __syncthreads();
    const double m = red[0];
    __syncthreads();   // every thread has read m before red[0] is reused for the sum

    for (int i = lo + (int) threadIdx.x; i < hi; i += (int) blockDim.x) sc[i - lo] = std::exp(sc[i - lo] - m);
    __syncthreads();

    red[threadIdx.x] = 0.0;
    for (int i = lo + (int) threadIdx.x; i < hi; i += (int) blockDim.x) red[threadIdx.x] += sc[i - lo];
    __syncthreads();
    if (threadIdx.x == 0) {
        double l = 0.0;
        for (int t = 0; t < (int) blockDim.x; ++t) l += red[t];
        red[0] = l;
        part[0] = m;
        part[1] = l;
    }
    __syncthreads();

    const float* v = g + dim;
    for (int d = (int) threadIdx.x; d < dim; d += (int) blockDim.x) {
        double o = 0.0;
        const float* vr = v + d;
        for (int i = lo; i < hi; ++i) o += sc[i - lo] * (double) vr[(size_t) i * 2 * (size_t) dim];
        part[2 + d] = o;
    }
}

// ---- the merge: one block a (row, head), head_merge's combine - every thread the max and the sum in split
// order (the same values), its stride of the output's columns.
__global__ void mqa_merge_kernel(const double* partials, int splits, int heads, int dim, float* out) {
    const int row = blockIdx.x, h = blockIdx.y;
    const size_t w = (size_t) (2 + dim);
    const double* parts = partials + ((size_t) row * heads + h) * splits * w;
    double m = -HUGE_VAL;
    for (int j = 0; j < splits; ++j) m = std::fmax(m, parts[(size_t) j * w]);
    float* o = out + ((size_t) row * heads + h) * dim;
    if (m == -HUGE_VAL) {
        for (int d = (int) threadIdx.x; d < dim; d += (int) blockDim.x) o[d] = 0.0f;
        return;
    }
    double l = 0.0;
    for (int j = 0; j < splits; ++j) l += parts[(size_t) j * w + 1] * std::exp(parts[(size_t) j * w] - m);
    for (int d = (int) threadIdx.x; d < dim; d += (int) blockDim.x) {
        double acc = 0.0;
        for (int j = 0; j < splits; ++j) acc += parts[(size_t) j * w + 2 + d] * std::exp(parts[(size_t) j * w] - m);
        o[d] = (float) (acc / l);
    }
}

}  // namespace nemochonk::mqa
