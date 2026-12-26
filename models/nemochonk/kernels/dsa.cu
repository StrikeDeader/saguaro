// models/nemochonk/kernels/dsa.cu - the NemoChonk DSA library's kernels (PLAN-nemochonk N0.5): the two norms,
// the indexer's scores and the top-2048 pick, as CUDA and HIP from one source (ARCH 0's rule: compile-definition
// variants of one source tree, never an #include of a .cu).
//
// Every kernel body calls the SAME inline function the CPU test checks (kernels/dsa.hpp): layer_norm and
// score_f32 verbatim, and score_i8's arithmetic - the one place the device does its own work is the dot, where
// __dp4a replaces four multiplies and adds with the hardware's signed 8-bit dot product and accumulates the same
// exact int32 the CPU core does (the tree's rule: a kernel checked against another copy of itself proves
// nothing, so the reference is the validated scalar path, not a second kernel).
//
// Shapes: one block a query row for the scores (its threads over the row's keys; the row's queries are
// quantized to Q8_0 a 32-block into shared memory once, as ggml-cpu rounds them), one block a row for the pick
// (a contiguous chunk a thread, four 8-bit radix passes over the ordered keys to find the k-th value, then the
// picks written in position order - DS4's topk_block selection, placed by a shared scan and not by atomics, so
// the order is the same run after run), and one thread a row for the norms (a row is 128 values; the
// sequential sum is the CPU core's own order).
//
// Not here, and why: the int8 tensor-core and WMMA variants of the score (DS4's DS4_INDEX_TC paths) are a tuning
// step, not a correctness one.  This tree has no nvcc and no hipcc, so what lands is the one path whose
// arithmetic the CPU test pins; the tile shapes and the wave32 tuning are N0.11's.
#include "nemochonk/kernels/dsa.hpp"
#include "nemochonk/kernels/dsa_device.hpp"
#include "nemochonk/kernels/topk_body.cuh"

namespace nemochonk::dsa {

// ---- the norms: one thread a row, the CPU core's own layer_norm
__global__ void layer_norm_kernel(const float* x, const float* w, const float* b, int n, float eps, int rows,
                                  float* y) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= rows) return;
    layer_norm(x + (size_t) t * n, w, b, n, eps, y + (size_t) t * n);
}

// ---- the f32 scores: one block a row, its threads over the row's keys, score_f32 per key
__global__ void index_score_f32_kernel(const float* iq, const float* ik, const float* iw, int n0, int T, int n,
                                       int heads, int dim, float* out) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int lim = n0 + t + 1;
    const float* q = iq + (size_t) t * heads * dim;
    const float* w = iw + (size_t) t * heads;
    float* row = out + (size_t) t * n;
    for (int s = threadIdx.x; s < n; s += blockDim.x)
        row[s] = s < lim ? score_f32(q, ik + (size_t) s * dim, w, heads, dim) : -HUGE_VALF;
}

// ---- the int8 scores: one block a row.  The row's queries go to shared memory as Q8_0 blocks, then each thread
// scores the keys of its stride with __dp4a over the store's int8 rows (its codes 4-byte aligned: dim a
// multiple of 4, which the activation block already requires).
__global__ void index_score_i8_kernel(const float* iq, const float* iw, const std::int8_t* kcode,
                                      const float* kscale, int n0, int T, int n, int heads, int dim, float* out) {
    extern __shared__ unsigned char smem[];
    std::int8_t* qc = (std::int8_t*) smem;               // heads * dim codes
    float* qs = (float*) (qc + (size_t) heads * dim);    // heads * dim / kActBlock scales
    const int t = blockIdx.x;
    if (t >= T) return;
    const int lim = n0 + t + 1;
    const float* q = iq + (size_t) t * heads * dim;
    const float* w = iw + (size_t) t * heads;
    float* row = out + (size_t) t * n;
    const int nblocks = heads * dim / kActBlock;
    for (int b = threadIdx.x; b < nblocks; b += blockDim.x) {
        float amax = 0.0f;
        const float* p = q + b * kActBlock;
        for (int j = 0; j < kActBlock; ++j) amax = fmaxf(amax, fabsf(p[j]));
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        qs[b] = amax != 0.0f ? f16_round(amax / 127.0f) : 0.0f;
        // rintf: the current rounding mode's nearest, ties to even - the CPU core's std::nearbyint
        for (int j = 0; j < kActBlock; ++j) qc[b * kActBlock + j] = (std::int8_t) rintf(p[j] * id);
    }
    __syncthreads();
    const int blocks = dim / kActBlock;
    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        if (s >= lim) {
            row[s] = -HUGE_VALF;
            continue;
        }
        const std::int8_t* k = kcode + (size_t) s * dim;
        float acc = 0.0f;
        for (int h = 0; h < heads; ++h) {
            float dot = 0.0f;
            for (int b = 0; b < blocks; ++b) {
                int sum = 0;
                const std::int8_t* qp = qc + (size_t) h * dim + b * kActBlock;
                const std::int8_t* kp = k + b * kActBlock;
                for (int j = 0; j < kActBlock; j += 4) {
                    int a, c;
                    std::memcpy(&a, qp + j, 4);
                    std::memcpy(&c, kp + j, 4);
                    sum = __dp4a(a, c, sum);
                }
                dot += qs[(size_t) h * blocks + b] * (float) sum;
            }
            acc += fmaxf(dot, 0.0f) * kscale[s] * w[h];
        }
        row[s] = acc;
    }
}

// the pick (topk_body.cuh): one block a row, kTopkBlock threads
__global__ void topk_kernel(const float* score, long long stride, int n0, int T, int topk, int* out, float* margin) {
    const int t = blockIdx.x;
    if (t < T) topk_row(score + (size_t) t * stride, n0 + t + 1, topk, out + (size_t) t * topk, margin + t);
}

}  // namespace nemochonk::dsa
