// src/kernels/cuda/splitk.cu - the inner-dimension (split-K) splits of the wide batched steps, qe7 (the k5
// QEngine survey's idea 10, SURVEY.md): see include/saguaro_qfn/kernels/splitk.hpp for the policy.
//
// Two matrices of a batch window are small enough that one block per output tile leaves the machine waiting
// on the weight read - the router's projection (n_expert rows over n_embd, the BF16 MMVF of native_bf16.cu)
// and the DeltaNet a/b projections (2 * ssm_v_heads rows over n_embd, the a/b body of verify_kernels.cu).
// Each here cuts the reduction axis into `splits` ranges (splitk::unit_range) and gives every (output, split)
// pair its own block: the per-split accumulation is the unsplit kernel's own, restricted to the split's
// range - the router's pair walk with its two ordered FMAs, the warp butterfly and the block's zero-padded
// tree; a/b's eight-FMA-per-chunk walk and its warp butterfly - so at splits = 1 the output is the unsplit
// kernel's bit for bit, and at splits > 1 the only change is that the partial sums are combined in split
// order (splitk::combine_strided, the same definition the CPU reference and splitk_test use).  That reorders
// the sum, which can move a near-tie: the setting is off by default and the card A/B with the KL harness is
// the manager's (REPORT-qe7-router-split.md).
//
// The partials buffer is laid out [split][row][slot] with kPartK slots per row (a window holds at most
// kVerifyMaxT rows); one output's partials are `rows * kPartK` floats apart, and the reduce kernels walk
// them with combine_strided.  SAGUARO_ROUTER_SPLITK / SAGUARO_GDNAB_SPLITK (docs/SETTINGS.md) pick the
// splits; the engine carves the buffer from the verify arena (splitk::splitk_scratch_floats).
#include "saguaro_qfn/kernels/splitk.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

// the router kernel's own helpers, mirrored from native_bf16.cu (the same butterfly the MMVF walks)
__device__ __forceinline__ float splitk_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

// the block size the MMVF family picks for a reduction axis (native_bf16.cu's mmvf_block_size, same rule:
// the candidate that walks the fewest pair iterations)
int splitk_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

// ---- the router: bf16_f32_mmvf_multi_kernel restricted to one split's pair range, per (output, split) ----
//
// blockIdx.x = output * splits + split (the splits of one output adjacent: they read the same activation
// rows, so the second one's reads hit L2).  Everything else - the pair walk's two ordered FMAs, the warp
// butterfly, the block's tree over the zero-padded warp sums - is the multi kernel's, so the partial a block
// writes is exactly what its own unsplit launch would have added into.
template <int BLOCK_SIZE, int NT>
__global__ void bf16_f32_mmvf_splitk_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                            float* __restrict__ partials, int n_in, int n_out, int splits) {
    const int o = blockIdx.x / splits;
    const int s = blockIdx.x % splits;
    const int t = threadIdx.x;
    int begin = 0, end = 0;
    splitk::unit_range(n_in / 2, splits, s, &begin, &end);
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(w + (size_t) o * n_in);
    __shared__ float smem[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) smem[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    for (int pair = begin + t; pair < end; pair += BLOCK_SIZE) {
        const uint32_t weight = __ldg(weights2 + pair);
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
            // Match the two ordered multiply-adds in the multi kernel, not a pair sum followed by one add.
            acc[k] = __fmaf_rn(w0, input.x, acc[k]);
            acc[k] = __fmaf_rn(w1, input.y, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = splitk_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k) smem[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = splitk_warp_sum(smem[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            partials[((size_t) s * n_out + o) * splitk::kPartK + k] = acc[k];
}

// one thread per output row: the splits' partials combined in split order (splitk::combine_strided), the
// only place the split changes the bits
__global__ void bf16_f32_mmvf_splitk_reduce_kernel(const float* __restrict__ partials, float* __restrict__ y,
                                                   int64_t ldy, int n_out, int n_tok, int splits) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    for (int k = 0; k < n_tok; ++k) {
        const float* p = partials + (size_t) o * splitk::kPartK + k;
        y[(size_t) k * ldy + o] = splitk::combine_strided(p, (int64_t) n_out * splitk::kPartK, splits);
    }
}

// ---- the a/b gates: gdn_ab_body restricted to one split's chunk range, one warp (one row) per block ----
//
// The body's eight ordered FMAs per chunk and its warp butterfly, unchanged; the epilogue (sigmoid / the
// softplus gate) moves to the reduce kernel, which combines the partials first - it must, the body applies
// it to the whole row's sum.  row = blockIdx.x / splits, the splits of one row adjacent (they read the same
// weight row).
template <int MAX_T, bool EXACT_T>
__global__ void gdn_ab_splitk_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                     const uint16_t* __restrict__ wb, float* __restrict__ partials, int n, int h_v,
                                     int T, int splits) {
    const int row = blockIdx.x / splits;
    const int s = blockIdx.x % splits;
    const int lane = threadIdx.x;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    int begin = 0, end = 0;
    splitk::unit_range(n / 8, splits, s, &begin, &end);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
    for (int j = begin + lane; j < end; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float a = acc[t];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!EXACT_T && t >= T) break;
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        partials[((size_t) s * 2 * h_v + row) * splitk::kPartK + t] = a;
    }
}

// the same from Q8_0 rows (Qwen4's ssm_beta_alpha as the GGUF stores it): the q8 kernel's own decode - a
// lane's 8 values are a quarter of a 34-byte block, w = d * q exactly in fp32 - and the same eight FMAs,
// restricted to the split's chunk range.  The partials and the reduce are the BF16 form's.
template <int MAX_T, bool EXACT_T>
__global__ void gdn_ab_splitk_q8_kernel(const float* __restrict__ x, const uint8_t* __restrict__ wa,
                                        const uint8_t* __restrict__ wb, float* __restrict__ partials, int n, int h_v,
                                        int T, int splits) {
    const int row = blockIdx.x / splits;
    const int s = blockIdx.x % splits;
    const int lane = threadIdx.x;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint8_t* wr = (is_beta ? wb : wa) + (size_t) r * (n / 32) * 34;
    int begin = 0, end = 0;
    splitk::unit_range(n / 8, splits, s, &begin, &end);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
    for (int j = begin + lane; j < end; j += 32) {
        const uint8_t* blk = wr + (j >> 2) * 34;
        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + 8 * (j & 3));   // 2-byte aligned (34-byte blocks)
        const float d = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const unsigned short*>(blk))));
        float w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned short v = __ldg(reinterpret_cast<const unsigned short*>(q16 + i));
            w[2 * i] = d * (float) (int8_t) (v & 0xff);
            w[2 * i + 1] = d * (float) (int8_t) (v >> 8);
        }
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float a = acc[t];
            a = fmaf(w[0], xa.x, a); a = fmaf(w[1], xa.y, a);
            a = fmaf(w[2], xa.z, a); a = fmaf(w[3], xa.w, a);
            a = fmaf(w[4], xb.x, a); a = fmaf(w[5], xb.y, a);
            a = fmaf(w[6], xb.z, a); a = fmaf(w[7], xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!EXACT_T && t >= T) break;
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        partials[((size_t) s * 2 * h_v + row) * splitk::kPartK + t] = a;
    }
}

// one thread per (row, token): the partials combined in split order, then the body's own epilogue on the
// whole row's sum - beta's sigmoid, the gate's softplus times ssm_a
__global__ void gdn_ab_splitk_reduce_kernel(const float* __restrict__ partials, const float* __restrict__ dt,
                                            const float* __restrict__ ssm_a, float* __restrict__ gate,
                                            float* __restrict__ beta, int h_v, int T, int splits) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 2 * h_v * T) return;
    const int row = idx / T, t = idx % T;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const float* p = partials + (size_t) row * splitk::kPartK + t;
    const float a = splitk::combine_strided(p, (int64_t) 2 * h_v * splitk::kPartK, splits);
    if (is_beta) {
        beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
    } else {
        const float v = a + dt[r];
        const float sp = v > 20.0f ? v : log1pf(__expf(v));
        gate[(size_t) t * h_v + r] = sp * ssm_a[r];
    }
}

void finish(void* stream, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    (void) stream;
}

template <int B>
void launch_mmvf_splitk(const float* x, int64_t ldx, const uint16_t* w, float* partials, int ni, int no, int nt,
                        int sp, unsigned grid, cudaStream_t st) {
    switch (nt) {
        case 1: bf16_f32_mmvf_splitk_kernel<B, 1><<<grid, B, 0, st>>>(x, ldx, w, partials, ni, no, sp); break;
        case 2: bf16_f32_mmvf_splitk_kernel<B, 2><<<grid, B, 0, st>>>(x, ldx, w, partials, ni, no, sp); break;
        case 3: bf16_f32_mmvf_splitk_kernel<B, 3><<<grid, B, 0, st>>>(x, ldx, w, partials, ni, no, sp); break;
        case 4: bf16_f32_mmvf_splitk_kernel<B, 4><<<grid, B, 0, st>>>(x, ldx, w, partials, ni, no, sp); break;
        case 5: bf16_f32_mmvf_splitk_kernel<B, 5><<<grid, B, 0, st>>>(x, ldx, w, partials, ni, no, sp); break;
        case 6: bf16_f32_mmvf_splitk_kernel<B, 6><<<grid, B, 0, st>>>(x, ldx, w, partials, ni, no, sp); break;
        case 7: bf16_f32_mmvf_splitk_kernel<B, 7><<<grid, B, 0, st>>>(x, ldx, w, partials, ni, no, sp); break;
        default: bf16_f32_mmvf_splitk_kernel<B, 8><<<grid, B, 0, st>>>(x, ldx, w, partials, ni, no, sp); break;
    }
}

}  // namespace

void bf16_gemv_fp32_mmvf_splitk(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in,
                                int64_t n_out, int n_tok, int splits, float* partials, void* stream) {
    const int sp = splitk::splits_for(splits);
    if (sp < 2 || n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() || n_out <= 0 ||
        n_out > std::numeric_limits<int>::max() || n_tok < 1 || n_tok > splitk::kPartK || (ldx & 1) != 0 ||
        x == nullptr || w == nullptr || y == nullptr || partials == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument(
            "bf16_gemv_fp32_mmvf_splitk: 2 or 4 splits, 1..8 rows, even n_in/ldx, aligned pointers, a partials "
            "buffer of splitk::splitk_scratch_floats(n_out) floats");
    const cudaStream_t st = (cudaStream_t) stream;
    const int ni = (int) n_in, no = (int) n_out;
    const unsigned grid = (unsigned) (no * sp);
    switch (splitk_block_size(n_in)) {
        case 32: launch_mmvf_splitk<32>(x, ldx, w, partials, ni, no, n_tok, sp, grid, st); break;
        case 64: launch_mmvf_splitk<64>(x, ldx, w, partials, ni, no, n_tok, sp, grid, st); break;
        case 96: launch_mmvf_splitk<96>(x, ldx, w, partials, ni, no, n_tok, sp, grid, st); break;
        case 128: launch_mmvf_splitk<128>(x, ldx, w, partials, ni, no, n_tok, sp, grid, st); break;
        case 160: launch_mmvf_splitk<160>(x, ldx, w, partials, ni, no, n_tok, sp, grid, st); break;
        case 192: launch_mmvf_splitk<192>(x, ldx, w, partials, ni, no, n_tok, sp, grid, st); break;
        case 224: launch_mmvf_splitk<224>(x, ldx, w, partials, ni, no, n_tok, sp, grid, st); break;
        default: launch_mmvf_splitk<256>(x, ldx, w, partials, ni, no, n_tok, sp, grid, st); break;
    }
    bf16_f32_mmvf_splitk_reduce_kernel<<<(unsigned) ((no + 255) / 256), 256, 0, st>>>(partials, y, ldy, no, n_tok, sp);
    finish(st, "bf16_gemv_fp32_mmvf_splitk");
}

void gdn_ab_splitk(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt,
                   const float* ssm_a, float* gate, float* beta, int n_embd, int h_v, int n_tok, int splits,
                   float* partials, void* stream) {
    const int sp = splitk::splits_for(splits);
    if (sp < 2 || n_embd % 8 != 0 || n_embd <= 0 || h_v <= 0 || n_tok < 1 || n_tok > splitk::kPartK || x == nullptr ||
        w_alpha == nullptr || w_beta == nullptr || dt == nullptr || ssm_a == nullptr || gate == nullptr ||
        beta == nullptr || partials == nullptr || (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        throw std::invalid_argument(
            "gdn_ab_splitk: 2 or 4 splits, n_embd a multiple of 8, 1..8 rows, aligned pointers, a partials "
            "buffer of splitk::splitk_scratch_floats(2 * h_v) floats");
    const cudaStream_t st = (cudaStream_t) stream;
    const unsigned grid = (unsigned) (2 * h_v * sp);
    switch (n_tok) {
        case 1: gdn_ab_splitk_kernel<1, true><<<grid, 32, 0, st>>>(x, w_alpha, w_beta, partials, n_embd, h_v, n_tok, sp); break;
        case 2: gdn_ab_splitk_kernel<2, true><<<grid, 32, 0, st>>>(x, w_alpha, w_beta, partials, n_embd, h_v, n_tok, sp); break;
        case 3: gdn_ab_splitk_kernel<3, true><<<grid, 32, 0, st>>>(x, w_alpha, w_beta, partials, n_embd, h_v, n_tok, sp); break;
        case 4: gdn_ab_splitk_kernel<4, true><<<grid, 32, 0, st>>>(x, w_alpha, w_beta, partials, n_embd, h_v, n_tok, sp); break;
        case 5: gdn_ab_splitk_kernel<5, true><<<grid, 32, 0, st>>>(x, w_alpha, w_beta, partials, n_embd, h_v, n_tok, sp); break;
        case 6: gdn_ab_splitk_kernel<6, true><<<grid, 32, 0, st>>>(x, w_alpha, w_beta, partials, n_embd, h_v, n_tok, sp); break;
        case 7: gdn_ab_splitk_kernel<7, true><<<grid, 32, 0, st>>>(x, w_alpha, w_beta, partials, n_embd, h_v, n_tok, sp); break;
        default: gdn_ab_splitk_kernel<8, true><<<grid, 32, 0, st>>>(x, w_alpha, w_beta, partials, n_embd, h_v, n_tok, sp); break;
    }
    const unsigned rgrid = (unsigned) ((2 * h_v * n_tok + 255) / 256);
    gdn_ab_splitk_reduce_kernel<<<rgrid, 256, 0, st>>>(partials, dt, ssm_a, gate, beta, h_v, n_tok, sp);
    finish(st, "gdn_ab_splitk");
}

void gdn_ab_splitk_q8(const float* x, const void* w_alpha, const void* w_beta, const float* dt, const float* ssm_a,
                      float* gate, float* beta, int n_embd, int h_v, int n_tok, int splits, float* partials,
                      void* stream) {
    const int sp = splitk::splits_for(splits);
    if (sp < 2 || n_embd % 32 != 0 || n_embd <= 0 || h_v <= 0 || n_tok < 1 || n_tok > splitk::kPartK || x == nullptr ||
        w_alpha == nullptr || w_beta == nullptr || dt == nullptr || ssm_a == nullptr || gate == nullptr ||
        beta == nullptr || partials == nullptr || (reinterpret_cast<uintptr_t>(x) & 15u) != 0)
        throw std::invalid_argument(
            "gdn_ab_splitk_q8: 2 or 4 splits, n_embd a multiple of 32, 1..8 rows, aligned pointers, a partials "
            "buffer of splitk::splitk_scratch_floats(2 * h_v) floats");
    const cudaStream_t st = (cudaStream_t) stream;
    const unsigned grid = (unsigned) (2 * h_v * sp);
    const auto* wa = (const uint8_t*) w_alpha;
    const auto* wb = (const uint8_t*) w_beta;
    switch (n_tok) {
        case 1: gdn_ab_splitk_q8_kernel<1, true><<<grid, 32, 0, st>>>(x, wa, wb, partials, n_embd, h_v, n_tok, sp); break;
        case 2: gdn_ab_splitk_q8_kernel<2, true><<<grid, 32, 0, st>>>(x, wa, wb, partials, n_embd, h_v, n_tok, sp); break;
        case 3: gdn_ab_splitk_q8_kernel<3, true><<<grid, 32, 0, st>>>(x, wa, wb, partials, n_embd, h_v, n_tok, sp); break;
        case 4: gdn_ab_splitk_q8_kernel<4, true><<<grid, 32, 0, st>>>(x, wa, wb, partials, n_embd, h_v, n_tok, sp); break;
        case 5: gdn_ab_splitk_q8_kernel<5, true><<<grid, 32, 0, st>>>(x, wa, wb, partials, n_embd, h_v, n_tok, sp); break;
        case 6: gdn_ab_splitk_q8_kernel<6, true><<<grid, 32, 0, st>>>(x, wa, wb, partials, n_embd, h_v, n_tok, sp); break;
        case 7: gdn_ab_splitk_q8_kernel<7, true><<<grid, 32, 0, st>>>(x, wa, wb, partials, n_embd, h_v, n_tok, sp); break;
        default: gdn_ab_splitk_q8_kernel<8, true><<<grid, 32, 0, st>>>(x, wa, wb, partials, n_embd, h_v, n_tok, sp); break;
    }
    const unsigned rgrid = (unsigned) ((2 * h_v * n_tok + 255) / 256);
    gdn_ab_splitk_reduce_kernel<<<rgrid, 256, 0, st>>>(partials, dt, ssm_a, gate, beta, h_v, n_tok, sp);
    finish(st, "gdn_ab_splitk_q8");
}

}  // namespace strata::kernels