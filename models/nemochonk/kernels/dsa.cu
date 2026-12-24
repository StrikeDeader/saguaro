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

namespace nemochonk::dsa {

// ---- the ordered key: the float's bits mapped so an unsigned compare orders the floats (DS4's ord_key, by
// memcpy so no intrinsic is needed), and its inverse for the margin
__device__ __forceinline__ std::uint32_t ord_key(float f) {
    std::uint32_t b;
    std::memcpy(&b, &f, 4);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float un_ord_key(std::uint32_t u) {
    std::uint32_t b = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
__device__ __forceinline__ int clamp_i(int v, int lo, int hi) {
    if (hi < lo) return lo;
    return v < lo ? lo : (v > hi ? hi : v);
}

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

// ---- the pick: one block a row, kTopkBlock threads.  The k-th largest value comes out of four 8-bit radix
// passes over the row's ordered keys; the picks are then the positions above it and the first of its ties, in
// position order, each thread's chunk placed by a shared scan of the counts before it.
__global__ void topk_kernel(const float* score, long long stride, int n0, int T, int topk, int* out, float* margin) {
    __shared__ unsigned hist[256];
    __shared__ int cnt_gt[kTopkBlock], cnt_eq[kTopkBlock], base_eq[kTopkBlock], base_sel[kTopkBlock];
    const int t = blockIdx.x;
    if (t >= T) return;
    const int n = n0 + t + 1;
    const float* vals = score + (size_t) t * stride;
    int* row = out + (size_t) t * topk;
    if (n <= topk) {   // the dense path: every position is a pick, in order, and there is no cut to margin
        for (int i = threadIdx.x; i < n; i += blockDim.x) row[i] = i;
        if (threadIdx.x == 0) margin[t] = HUGE_VALF;
        return;
    }
    const int k = topk;
    const int lo = (int) ((long long) n * threadIdx.x / blockDim.x);
    const int hi = (int) ((long long) n * (threadIdx.x + 1) / blockDim.x);

    // the radix state lives in shared memory: thread 0 picks each pass's digit and every thread must see it
    // (as thread-local values only thread 0 had them - the other threads filtered with prefix 0 / mask 0 and cut
    // at 0, G1's wrong picks on the card)
    __shared__ std::uint32_t s_prefix, s_mask;
    __shared__ int s_remaining;
    if (threadIdx.x == 0) s_prefix = 0, s_mask = 0, s_remaining = k;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        const std::uint32_t prefix = s_prefix, mask = s_mask;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        for (int i = lo; i < hi; ++i) {
            const std::uint32_t u = ord_key(vals[i]);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                const int h = (int) hist[d];
                if (cum + h >= s_remaining) {
                    s_prefix |= (std::uint32_t) d << shift;
                    s_mask |= 0xffu << shift;
                    s_remaining -= cum;
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }
    const std::uint32_t thr = s_prefix;
    const int remaining = s_remaining;

    int gt = 0, eq = 0, nb = 0;
    std::uint32_t below = 0;
    for (int i = lo; i < hi; ++i) {
        const std::uint32_t u = ord_key(vals[i]);
        gt += u > thr ? 1 : 0;
        eq += u == thr ? 1 : 0;
        if (u < thr) {
            below = below > u ? below : u;
            ++nb;
        }
    }
    cnt_gt[threadIdx.x] = gt;
    cnt_eq[threadIdx.x] = eq;
    // the largest value below the cut, or 0 where this thread has none - no ordinary float's ordered key is 0,
    // so 0 marks "none"
    __shared__ std::uint32_t below_s[kTopkBlock];
    below_s[threadIdx.x] = nb ? below : 0u;
    __syncthreads();
    // one scan: where each thread's picks start (the ones above the threshold and as many of its ties as the
    // block's remaining budget leaves it), so the row comes out in position order - the same every run
    if (threadIdx.x == 0) {
        int a = 0, b = 0, s = 0;
        for (int i = 0; i < (int) blockDim.x; ++i) {
            base_eq[i] = b;
            base_sel[i] = s;
            const int take = clamp_i(cnt_eq[i], 0, remaining - b);
            a += cnt_gt[i];
            b += cnt_eq[i];
            s += cnt_gt[i] + take;
        }
        // the margin is the k-th minus the (k+1)-th largest, the CPU core's own definition: when the ties at
        // the cut reach past the k-th position (a + b > k) the (k+1)-th largest IS the cut, so the margin is
        // 0; else it is the cut minus the largest value strictly below it.  below_s is visible here (the sync
        // above); 0 marks "no value below", and the fallback to the cut itself is what the all-tied row gives
        std::uint32_t mx = 0;
        for (int i = 0; i < (int) blockDim.x; ++i) mx = below_s[i] > mx ? below_s[i] : mx;
        margin[t] = a + b > k ? 0.0f : un_ord_key(thr) - un_ord_key(mx ? mx : thr);
    }
    __syncthreads();
    const int budget = clamp_i(eq, 0, remaining - base_eq[threadIdx.x]);
    int slot = base_sel[threadIdx.x], taken = 0;
    for (int i = lo; i < hi; ++i) {
        const std::uint32_t u = ord_key(vals[i]);
        if (u > thr) {
            row[slot++] = i;
        } else if (u == thr && taken < budget) {
            row[slot++] = i;
            ++taken;
        }
    }
}

}  // namespace nemochonk::dsa
