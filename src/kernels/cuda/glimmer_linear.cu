// src/kernels/cuda/glimmer_linear.cu - the linear layers' CUDA / HIP backend: ONE source for nvcc (sm_75+)
// and hipcc (wave32), running the same per-element body as the CPU backend (glimmer_linear_body.inc): the
// block decodes, the q8_1 quantise (its butterfly sum included) and the element ops are the body's
// GLM_LINEAR_DEVICE functions, so a block's bits and an element's op order are the same on every backend.
// What is per backend is the launch shape and the reductions: a norm's sum of squares reduces by a warp
// shuffle tree (nemochonk's gdp kernels' pattern - 32-thread blocks, wave32 on every target), and a GEMV
// output is one thread that accumulates its dot in double in element order like the CPU reference,
// dequantising its weight row block by block into a 256-element stack scratch.  That is the
// correctness-first shape (N0's precedent), and it is the shared entries' portable variant: the reads'
// MMQ pass is QFN's registry kernels as they are where the shape fits (the per-shape assessment is in
// REPORT-gl0-4-shared.md), and any shared-memory weight staging is a later job.
//
// It moved here from models/glimmer/kernels/linear.cu (GL0.4 as delivered) with the five shared rows;
// src/kernels/glimmer_linear_parity.cpp holds the CPU backends bitwise against the frozen family-local
// version, and the GPU's parity against the same is a card check (REPORT-gl0-4-shared.md).
//
// Pointer space: device pointers for every entry, EXCEPT embd_norm, which dequantises the embedding row
// on the HOST by design (glimmer_linear.hpp's note, the plan's "Q4_K row dequant on the host") and so
// takes host pointers here exactly as on the CPU backend - and runs no kernel at all.
#include "saguaro/kernels/glimmer_linear.hpp"

#include "saguaro/kernels/glimmer_linear_body.inc"

#include <cuda_runtime.h>

#include "saguaro/kernels/dp4a.hpp"   // sm_60: __dp4a -> the vmad fallback (the plan keeps sm_60 on q8_1, but the
                                   // source still compiles for it; sm_61+ and HIP take nothing from it)
#include "saguaro/kernels/glm_mmvq.hpp"     // the decode route's decision + the rows-a-warp tables (step 1)
#include "saguaro/kernels/mmvq_tc.hpp"      // 2..64 rows on int8 tensor cores (sm_75)
#include "saguaro/kernels/stream_scratch.hpp"
#include "saguaro/kernels/rdna_device.hpp"
#include "saguaro/kernels/native_mmvq.hpp"  // the family the decode GEMVs route to (native_mmvq / IL)

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// The norms' shuffle tree - rms_norm_kernel's sum and sandwich_kernel's two - reduces a 32-lane
// warp (offsets 16, 8, 4, 2, 1 under a full mask), and the launches are 32-thread blocks to match:
// wave32-only.  A raw wave64 target (gfx9 / CDNA) would have the tree sum lanes outside the block -
// the reduction and the launch would have to follow the wavefront size - so such a build fails here
// with this message rather than computing a wrong norm.  (engines/qfn's gfx906 path is exempt: its
// hip_compat shim remaps the shuffles to logical 32-lane warps, which is exactly what the tree
// wants.)  The family's own HIP builds are wave32 (the root's MAYA_ENABLE_HIP: gfx1100 / gfx1201).
#if defined(__HIP_DEVICE_COMPILE__) && !defined(SAGUARO_HIP_GFX906) &&                                    \
    (defined(__gfx900__) || defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) ||           \
     defined(__gfx942__) || defined(__gfx950__))
static_assert(false,
              "src/kernels/cuda/glimmer_linear.cu: the warp reduction is wave32-only; a wave64 target "
              "(gfx9 / CDNA) needs a wavefront-sized reduction and launch");
#endif

namespace maya::kernels {
namespace {

constexpr int64_t kThreads = 256;   ///< one thread per output element of the elementwise / GEMV kernels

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
        throw std::runtime_error("maya::kernels: unsupported ggml type " + std::to_string(type));
    if (n_in < min_n_in(type))
        throw std::runtime_error("maya::kernels: n_in " + std::to_string(n_in) + " below type " +
                                 std::to_string(type) + "'s minimum " + std::to_string(min_n_in(type)));
    if (n_in % 32 != 0)
        throw std::runtime_error("maya::kernels: n_in " + std::to_string(n_in) + " is not a multiple of 32");
}

// The per-token INT8 activation's dot (GL0.10), the CPU backend's two paths.  The integer types walk the
// weight blocks with the body's act_dot_block - the exact int32 code products and dp4a_mmq.hpp's fmaf
// combine per sub-block - in the same ascending order, so the sum is the CPU's bit for bit (the code
// products are order-free exact ints; the combine's order is the body's).  The other types dequantise the
// weight chunk and expand the activation (code * scale) into a 256-element scratch, accumulating in double
// in ascending element order - the CPU's dequant path, chunked so the order is unchanged.
__device__ float dot_act_i8(int type, const uint8_t* w, int64_t n_in, const uint8_t* xq_row) {
    const int8_t* aq = (const int8_t*) xq_row;
    const float d_row = detail::act_i8_read_scale(xq_row + n_in);
    if (act_int8_types(type)) {
        const int64_t be = detail::block_elems(type), bb = detail::block_bytes(type);
        float acc = 0.0f;
        for (int64_t k = 0; k < n_in; k += be)
            detail::act_dot_block(type, w + (k / be) * (size_t) bb, aq + k, d_row, acc);
        return acc;
    }
    double s = 0.0;
    float sc[256], xa[256];
    if (type == 0 || type == 1) {
        for (int64_t k = 0; k < n_in; k += 256) {
            const int64_t m = n_in - k < 256 ? n_in - k : 256;
            if (type == 0)
                detail::dequant_f32(w + 4 * k, sc, m);
            else
                detail::dequant_f16(w + 2 * k, sc, m);
            detail::act_i8_expand(aq + k, d_row, xa, m);
            for (int64_t j = 0; j < m; ++j) s += (double) sc[j] * (double) xa[j];
        }
        return (float) s;
    }
    const int64_t be = detail::block_elems(type), bb = detail::block_bytes(type);
    for (int64_t k = 0; k < n_in; k += be) {
        detail::dequant_block(type, w + (k / be) * (size_t) bb, sc);
        detail::act_i8_expand(aq + k, d_row, xa, be);
        for (int64_t j = 0; j < be; ++j) s += (double) sc[j] * (double) xa[j];
    }
    return (float) s;
}

// ---- the kernels.  The dots are the body's (glimmer_linear_body.inc's dot_f32_act / dot_q81_act,
// moved there in GL0.5 so the head's kernel runs the very same one): one weight row against one
// activation row, the CPU backend's accumulation order.

/// One 32-value block by one warp, a lane a value: detail::quantize_q81_block's bits (the max is order-free, the
/// sum is the butterfly it reproduces).
__device__ __forceinline__ void quantize_q81_warp(float x, detail::Q81Block* out) {
    const int lane = (int) (threadIdx.x & 31);
    float amax = fabsf(x), sum = x;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    }
    const float d = fminf(amax / 127.0f, 65504.0f);
    if (lane == 0) {
        out->d = maya::kernels::f16_from_f32(d);
        out->sum = maya::kernels::f16_from_f32(detail::clamp_fp16(sum));
    }
    out->qs[lane] = amax == 0.0f ? (int8_t) 0 : (int8_t) fmaxf(-127.0f, fminf(127.0f, roundf(x / d)));
}

/// One warp per (row, 32-value block).
__global__ void quantize_q81_kernel(const float* x, uint8_t* xq, int64_t n_in, int64_t rows) {
    const int64_t gid = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int64_t nb = n_in / 32;
    if (gid >= rows * nb) return;
    quantize_q81_warp(x[gid * 32 + (threadIdx.x & 31)], (detail::Q81Block*) xq + gid);
}

/// One thread per (row, output): the whole weight row's dot in this thread's order (dot_f32_act).
__global__ void gemv_kernel(int type, const uint8_t* w, const float* x, float* y, int64_t n_in,
                            int64_t n_out, int64_t rows, int64_t wrow_bytes) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * n_out) return;
    const int64_t r = gid / n_out, o = gid % n_out;
    const double s = detail::dot_f32_act(type, w + (size_t) o * (size_t) wrow_bytes, n_in,
                                         x + (size_t) r * (size_t) n_in);
    y[(size_t) r * (size_t) n_out + (size_t) o] = (float) s;
}

/// One thread per (row, output), the q8_1 activation's dot (dot_q81_act).
__global__ void gemv_q_kernel(int type, const uint8_t* w, const uint8_t* xq, float* y, int64_t n_in,
                              int64_t n_out, int64_t rows, int64_t wrow_bytes, int64_t xq_row_bytes) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * n_out) return;
    const int64_t r = gid / n_out, o = gid % n_out;
    const double s = detail::dot_q81_act(type, w + (size_t) o * (size_t) wrow_bytes, n_in,
                                         xq + (size_t) r * (size_t) xq_row_bytes);
    y[(size_t) r * (size_t) n_out + (size_t) o] = (float) s;
}

/// One warp per row: the per-token INT8 quantise (GL0.10).  The amax reduces by a shuffle tree - max is
/// exact and order-free, so the warp's amax is the CPU serial loop's bit for bit - then every lane quantises
/// its strided values with the body's per-element rule (the f32 scale amax / 127, the codes dividing it in
/// double, rint-even, clamped), and lane 0 writes the row's scale.  The all-zero row's scale is 0 and its
/// codes 0, as on the CPU.
__global__ void quantize_act_i8_kernel(const float* x, uint8_t* xq, int64_t n_in, int64_t rows) {
    const int64_t row = blockIdx.x;
    if (row >= rows) return;
    const float* src = x + (size_t) row * (size_t) n_in;
    uint8_t* dst = xq + (size_t) row * (size_t) act_i8_row_bytes(n_in);
    int8_t* codes = (int8_t*) dst;
    float amax = 0.0f;
    for (int64_t i = threadIdx.x; i < n_in; i += 32) amax = fmaxf(amax, fabsf(src[i]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float d32 = detail::act_i8_scale(amax);
    if (d32 == 0.0f) {
        for (int64_t i = threadIdx.x; i < n_in; i += 32) codes[i] = 0;
    } else {
        for (int64_t i = threadIdx.x; i < n_in; i += 32) {
            int q = detail::rint_even_i((double) src[i] / (double) d32);
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            codes[i] = (int8_t) q;
        }
    }
    if (threadIdx.x == 0) detail::act_i8_write_scale(dst + n_in, d32);
}

/// One thread per (row, output): the per-token INT8 activation's dot (dot_act_i8), the whole weight row in
/// this thread's order.  This is the bit-exact MMQ the plan's GEMV / MMQ variants rest on: gemv_q_i8 (the
/// decode reads) and mmq_i8 (the batch reads) both run it, the row tiling being the launch's.  The
/// tensor-core forms the plan names for the wider reads - sm_75 IMMA, HIP iu8 WMMA - are the accelerated
/// variants a card check must validate before the engine selects them; this is the path they must agree with.
__global__ void mmv_q_i8_kernel(int type, const uint8_t* w, const uint8_t* xq, float* y, int64_t n_in,
                                int64_t n_out, int64_t rows, int64_t wrow_bytes,
                                int64_t xq_row_bytes) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * n_out) return;
    const int64_t r = gid / n_out, o = gid % n_out;
    const float v = dot_act_i8(type, w + (size_t) o * (size_t) wrow_bytes, n_in,
                               xq + (size_t) r * (size_t) xq_row_bytes);
    y[(size_t) r * (size_t) n_out + (size_t) o] = v;
}

/// The sum of p[i]^2 over a row, by a block of warps: f32 lane sums, a shuffle tree per warp, the warps' sums in
/// order.  f32 because Turing runs f64 at 1/32 rate; a lane adds n / blockDim.x terms, so the rounding stays small.
/// `ws` is the block's shared scratch (one float per warp).  Ends with every thread holding the sum.
__device__ __forceinline__ float block_sum_sq(const float* p, int64_t n, float* ws) {
    float acc = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) acc += p[i] * p[i];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = acc;
    __syncthreads();
    float t = 0.0f;
    for (unsigned w = 0; w < (blockDim.x >> 5); ++w) t += ws[w];
    __syncthreads();   // ws may be written again after this
    return t;
}
constexpr unsigned kNormThreads = 256;

/// One block per row: the f32 sum of squares (block_sum_sq), then the scale and (x * scale) * w -
/// ggml-cpu's per-element op order, the reduction's add order per this backend (glimmer_linear.hpp's
/// numerics note).  w null is the weightless norm.
__global__ void rms_norm_kernel(const float* x, const float* w, float eps, int64_t n, float* y) {
    const int64_t row = blockIdx.x;
    const float* p = x + (size_t) row * (size_t) n;
    float* o = y + (size_t) row * (size_t) n;
    __shared__ float ws[kNormThreads / 32];
    const float scale = detail::rms_scale(block_sum_sq(p, n, ws) / (float) n, eps);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x)
        o[i] = detail::rms_elem(p[i], scale, w ? w[i] : 1.0f);
}

/// One block per row, the whole sandwich: the post-norm of y into the dynamic shared pa (n floats), the
/// residual into res_out, the pre-norm of the residual into pre, and - when quant - the q8_1 of pre.  The
/// quantise reads the body's block quantise, so its bits are the CPU backend's given the same pre.
/// post_w / pre_w null is a weightless norm - the element is (x * scale) * 1.0, the CPU backend's
/// tolerated semantics - guarded here as rms_norm_kernel guards w (the review's C1: the golden-parity
/// test passes pre_w null at l_out, and a device null deref would crash the first card check).
__global__ void sandwich_kernel(const float* y, const float* xin, const float* post_w, const float* pre_w,
                                float eps_post, float eps, float* res_out, float* pre, uint8_t* preq,
                                int64_t n, int quant) {
    extern __shared__ float pa[];   // (n floats; the launch sizes it)
    const int64_t row = blockIdx.x;
    const float* yr = y + (size_t) row * (size_t) n;
    const float* xr = xin + (size_t) row * (size_t) n;
    float* rr = res_out + (size_t) row * (size_t) n;
    float* pr = pre + (size_t) row * (size_t) n;

    __shared__ float ws[kNormThreads / 32];
    const float sc1 = detail::rms_scale(block_sum_sq(yr, n, ws) / (float) n, eps_post);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x)
        pa[i] = detail::rms_elem(yr[i], sc1, post_w ? post_w[i] : 1.0f);
    __syncthreads();
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) rr[i] = pa[i] + xr[i];

    __syncthreads();   // the sum reads every lane's residual
    const float sc2 = detail::rms_scale(block_sum_sq(rr, n, ws) / (float) n, eps);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x)
        pr[i] = detail::rms_elem(rr[i], sc2, pre_w ? pre_w[i] : 1.0f);
    __syncthreads();

    if (quant) {
        const int64_t nb = n / 32;
        detail::Q81Block* out = (detail::Q81Block*) preq;
        for (int64_t b = threadIdx.x; b < nb; b += blockDim.x)
            detail::quantize_q81_block(pr + b * 32, out + (size_t) row * (size_t) nb + b);
    }
}

/// The sandwich for n <= kWideNorm x 8 and 32 | n: 1024 threads hold their up to 8 values in registers, so a row
/// is read once and nothing waits on a store; a warp holds whole 32-value blocks for the quantise.
constexpr unsigned kWideNorm = 1024;
__global__ void sandwich_wide_kernel(const float* __restrict__ y, const float* __restrict__ xin,
                                     const float* __restrict__ post_w, const float* __restrict__ pre_w,
                                     float eps_post, float eps, float* __restrict__ res_out,
                                     float* __restrict__ pre, uint8_t* __restrict__ preq, int n, int quant) {
    const int t = (int) threadIdx.x;
    const size_t at = (size_t) blockIdx.x * (size_t) n;
    __shared__ float ws[kWideNorm / 32];
    auto total = [&](float acc) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if ((t & 31) == 0) ws[t >> 5] = acc;
        __syncthreads();
        float s = 0.0f;
        for (unsigned w = 0; w < kWideNorm / 32; ++w) s += ws[w];
        __syncthreads();
        return s;
    };
    float a[8], b[8], wp[8], wn[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = t + j * (int) kWideNorm;
        const bool in = i < n;
        a[j] = in ? y[at + i] : 0.0f;
        b[j] = in ? xin[at + i] : 0.0f;
        wp[j] = in && post_w ? post_w[i] : 1.0f;
        wn[j] = in && pre_w ? pre_w[i] : 1.0f;
    }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc += a[j] * a[j];
    const float sc1 = detail::rms_scale(total(acc) / (float) n, eps_post);
    acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        a[j] = detail::rms_elem(a[j], sc1, wp[j]) + b[j];
        acc += a[j] * a[j];
    }
    const float sc2 = detail::rms_scale(total(acc) / (float) n, eps);
    detail::Q81Block* q = (detail::Q81Block*) preq + (size_t) blockIdx.x * (size_t) (n / 32);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = t + j * (int) kWideNorm;
        if (i >= n) break;   // a whole warp's: 32 divides n
        const float v = detail::rms_elem(a[j], sc2, wn[j]);
        res_out[at + i] = a[j];
        pre[at + i] = v;
        if (quant) quantize_q81_warp(v, q + (i >> 5));
    }
}

__global__ void silu_mul_kernel(const float* gate, const float* up, float* act, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) act[i] = detail::silu_f(gate[i]) * up[i];
}

/// rows 1..16 (decode, verify) go in one launch; the reads (more rows) chunk into launches of at most 8
/// rows, glimmer_linear.hpp's note.
int64_t row_chunk(int64_t rows) { return rows <= 16 ? rows : 8; }

// ---- the MMVQ route (PLAN-gl-speed-mmvq.md step 1, widened by PLAN-gl-fast-routes.md step 1): the decode
// GEMVs' and the reads' bandwidth-bound path.  The decision is glm_mmvq.hpp's pure function (the CPU test
// pins it: models/glimmer/tests/glm_mmvq_route_test.cpp); this is the backend's wiring - the switch, the
// card's compute capability, the interleaved copy's scratch - and the launches the route's answer names.
// The call shape is QFN's (engines/qfn/src/core/verify.cpp:1815-1826's mm lambda and :1784-1804's
// quant_in: quantize once, then native_mmvq, or native_q8_1_interleave + native_mmvq_il where the table
// says the interleaved kernel takes the shape; the wide window's column groups of 8 are the same file's
// mmvq_columns :1386-1395, and the one-column shape is engines/qfn/src/core/layer.cpp:211-213).  The head
// (models/glimmer/kernels/head.cu) routes its own dot the same way - its epilogue and the vocab shard are
// family-local, so it keeps its kernel and gains a scratch + an epilogue launch - and gemv (the
// f32-activation entry) is not routed: native_mmvq reads no element type, which is the route's whole
// fallback list (glm_mmvq.hpp).


// This device's compute capability for the tables (major * 10 + minor), per device ordinal; on HIP
// kCcRdna4 for a gfx12 card (mmvq_tc runs there, the IL kernels do not), else 0.
int device_cc() {
#if defined(__HIPCC__)
    return rdna4_device() ? kCcRdna4 : 0;
#else
    static int cc[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        cc[dev] = maj * 10 + mnr;
    }
    return cc[dev];
#endif
}

// The interleaved copy's device scratch (the Q8_1 blocks stay the caller's - only the copy is ours).
uint8_t* il_scratch(std::size_t bytes, void* stream) {
    static StreamScratch s;
    return (uint8_t*) s.get(bytes, stream);
}

// mmvq_tc's activation copy: made once, sized for 64 rows of 33280 values (the drafter's five taps), so a captured
// graph never meets an allocation or a moved buffer.  nullptr: a wider matrix, or no room.
uint8_t* tc_scratch(std::size_t bytes, void* stream) {
    constexpr std::size_t kBytes = std::size_t(64 / 8) * (33280 / 32) * 320;
    static StreamScratch s;
    return bytes > kBytes ? nullptr : (uint8_t*) s.get(kBytes, stream);
}

// The stream a routed call enqueues on: the caller's, or the legacy one when the caller passed null
// (native_mmvq's contract: an explicit non-null stream, native_mmvq.hpp:11 - src/core/glm_model.cu:484
// passes cudaStreamLegacy the same way).  The entry's own sync() still device-syncs a null-stream call.
void* routed_stream(void* stream) { return stream != nullptr ? stream : (void*) cudaStreamLegacy; }

}  // namespace

// SAGUARO_GLM_MMVQ: the one switch (registered in serve/env_switches.py by tools/gen_env_switch_table.py,
// allowlisted in config/env_reads_allow.txt): 0 keeps the per-row kernel for every entry; unset or
// any other value routes (measured on T4, P40 and RX 9070 XT, docs/PERF-LEDGER.md 12-25).  One reader for the whole lane - the family's own kernels (the
// drafter's projections, the head's dot) ask glm_mmvq_on() rather than reading the environment again.
bool glm_mmvq_on() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_GLM_MMVQ");
        const bool off = v != nullptr && v[0] == '0';
        if (off) std::fprintf(stderr, "glimmer: SAGUARO_GLM_MMVQ=0: the quantised products run on the plain kernels\n");
        return !off;
    }();
    return on;
}

void quantize_q8_1(const float* x, void* xq, int64_t n_in, int64_t rows, void* stream) {
    if (rows <= 0 || n_in <= 0 || n_in % 32 != 0) return;
    const int64_t n = rows * n_in;   // a lane a value
    const int blocks = (int) ((n + 255) / 256);
    quantize_q81_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(x, (uint8_t*) xq, n_in,
                                                                              rows);
    check("maya::kernels::quantize_q8_1");
    sync("maya::kernels::quantize_q8_1", stream);
}

void gemv(int type, const void* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t rows,
          void* stream) {
    require(type, n_in);
    if (rows <= 0) return;
    const int64_t wr = (int64_t) weight_bytes(type, n_in, 1);
    for (int64_t r0 = 0; r0 < rows; r0 += row_chunk(rows)) {
        const int64_t rc = rows - r0 < row_chunk(rows) ? rows - r0 : row_chunk(rows);
        const int64_t n = rc * n_out;
        const int blocks = (int) ((n + kThreads - 1) / kThreads);
        gemv_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
            type, (const uint8_t*) w, x + (size_t) r0 * (size_t) n_in, y + (size_t) r0 * (size_t) n_out,
            n_in, n_out, rc, wr);
        check("maya::kernels::gemv");
        sync("maya::kernels::gemv", stream);
    }
}

void gemv_q_reserve(void* stream) {
    if (glm_mmvq_on() && glm_mmvq::tc_takes(device_cc(), 12, 8, 256, 4096)) tc_scratch(1, routed_stream(stream));
}

namespace {
// gemv_q's body.  `tc_ready` (may be null): whether tc_scratch already holds this xq's rows, for callers that multiply
// one activation by several matrices in a row (qkv_gate).
void gemv_q_routed(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t rows,
                   void* stream, bool* tc_ready) {
    require(type, n_in);
    if (rows <= 0) return;
    // The MMVQ route (glm_mmvq.hpp): the decode window's bandwidth-bound path, and - PLAN-gl-fast-routes.md
    // step 1 - the reads' and the wide verifies' too, in ROW GROUPS.  native_mmvq's own shape check wants
    // int n_in / n_out, so a shape that does not fit stays on the per-row kernel rather than truncating;
    // the route's window (1..4 rows to the interleaved kernel, 5..kRouteMaxGroupRows to the family's
    // multi-column kernels; on sm_75 2..64 rows of Q4_K / Q5_K to the tensor cores, mmvq_tc.hpp), the
    // type's block and the switch are glm_mmvq::route's.  Any other call of more than
    // kRouteMaxGroupRows rows walks in groups of route_group()'s size (8 - the family's column ceiling,
    // native_mmvq.hpp:15-16, and QFN's own group for a wide window, verify.cpp's mmvq_columns :1386-1395),
    // each group's own answer; the gates do not depend on the row count, so the first group's answer
    // decides the whole call.  The output layout is unchanged: group g's rows land at y + r0 * n_out.
    if (glm_mmvq_routes(type, n_in, n_out)) {
        void* const s = routed_stream(stream);
        const int64_t xr = (int64_t) q8_1_row_bytes(n_in);
        const int cc = device_cc();
        int64_t rc = 0;
        for (int64_t r0 = 0; r0 < rows; r0 += rc) {
            rc = glm_mmvq::route_group(cc, type, rows - r0, n_in, n_out);
            const glm_mmvq::Route route = glm_mmvq::route(glm_mmvq_on(), cc, type, rc, n_in, n_out, true);
            const uint8_t* const xg = (const uint8_t*) xq + (size_t) r0 * (size_t) xr;
            float* const yg = y + (size_t) r0 * (size_t) n_out;
            if (route == glm_mmvq::kMmvqTc) {
                uint8_t* const xt = mmvq_tc_supported(type, w, (int) n_in, (int) rc)
                                        ? tc_scratch(mmvq_tc_act_bytes((int) n_in, (int) rc), s)
                                        : nullptr;
                if (xt != nullptr) {
                    const bool whole = rc == rows;   // the copy holds the caller's every row
                    if (!(whole && tc_ready != nullptr && *tc_ready)) mmvq_tc_prepare(xg, xt, (int) n_in, (int) rc, s);
                    if (tc_ready != nullptr) *tc_ready = whole;
                    mmvq_tc(type, w, xt, yg, (int) n_in, (int) n_out, (int) rc, s);
                    check("maya::kernels::gemv_q");
                    sync("maya::kernels::gemv_q", stream);
                    continue;
                }
                rc = glm_mmvq::route_group(rc);   // the family's plain kernels, 8 rows at a time
            }
            if (route == glm_mmvq::kMmvqIl) {
                // QFN's interleaved shape (verify.cpp:1812-1825): the copy of the group's q8_1 blocks, then
                // the rows-a-warp kernel over it.  No scratch (allocation failed): the family's plain
                // kernel - the same route's family, just without the interleaved copy.
                uint8_t* const xil = il_scratch(native_q8_1_il_bytes((int) n_in, (int) rc), s);
                if (xil != nullptr) {
                    native_q8_1_interleave(xg, xil, (int) n_in, (int) rc, s);
                    native_mmvq_il(type, w, xg, xil, yg, (int) n_in, (int) n_out, (int) rc, s);
                    check("maya::kernels::gemv_q");
                    sync("maya::kernels::gemv_q", stream);
                    continue;
                }
            }
            native_mmvq(type, w, xg, yg, (int) n_in, (int) n_out, (int) rc, s);
            check("maya::kernels::gemv_q");
            sync("maya::kernels::gemv_q", stream);
        }
        return;
    }
    const int64_t wr = (int64_t) weight_bytes(type, n_in, 1);
    const int64_t xr = (int64_t) q8_1_row_bytes(n_in);
    for (int64_t r0 = 0; r0 < rows; r0 += row_chunk(rows)) {
        const int64_t rc = rows - r0 < row_chunk(rows) ? rows - r0 : row_chunk(rows);
        const int64_t n = rc * n_out;
        const int blocks = (int) ((n + kThreads - 1) / kThreads);
        gemv_q_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
            type, (const uint8_t*) w, (const uint8_t*) xq + (size_t) r0 * (size_t) xr,
            y + (size_t) r0 * (size_t) n_out, n_in, n_out, rc, wr, xr);
        check("maya::kernels::gemv_q");
        sync("maya::kernels::gemv_q", stream);
    }
}

}  // namespace

void gemv_q(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int64_t rows,
            void* stream) {
    gemv_q_routed(type, w, xq, y, n_in, n_out, rows, stream, nullptr);
}

// The fusion is the composition, as on the CPU backend: the activation quantised once, all four reading
// that one buffer.  (The bitwise fused-vs-unfused check in models/glimmer's tests/linear_test.cpp holds
// here too, the entries being the same launches in the same order.)  The four gemv_q calls are the routed
// entry (step 1), so a quantised qkv_gate runs the family's kernels - but qkv_gate IS those four calls,
// so the composition still equals it bit for bit, and the route's answer is each projection's own.
void qkv_gate(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
              const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v, int64_t n_in,
              int64_t n_q, int64_t n_gate, int64_t n_k, int64_t n_v, int64_t rows, void* stream) {
    require(type, n_in);
    quantize_q8_1(x, xq, n_in, rows, stream);
    bool tc_ready = false;
    gemv_q_routed(type, wq, xq, y_q, n_in, n_q, rows, stream, &tc_ready);
    gemv_q_routed(type, w_gate, xq, y_gate, n_in, n_gate, rows, stream, &tc_ready);
    gemv_q_routed(type, wk, xq, y_k, n_in, n_k, rows, stream, &tc_ready);
    gemv_q_routed(type, wv, xq, y_v, n_in, n_v, rows, stream, &tc_ready);
}

void silu_mul(const float* gate, const float* up, float* act, int64_t n, void* stream) {
    if (n <= 0) return;
    const int blocks = (int) ((n + kThreads - 1) / kThreads);
    silu_mul_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(gate, up, act, n);
    check("maya::kernels::silu_mul");
    sync("maya::kernels::silu_mul", stream);
}

void swiglu(const float* gate, const float* up, float* act, void* actq, int64_t n, int64_t rows,
            void* stream) {
    silu_mul(gate, up, act, rows * n, stream);
    if (actq != nullptr) quantize_q8_1(act, actq, n, rows, stream);
}

void rms_norm(const float* x, const float* w, float eps, int64_t n, int64_t rows, float* y,
              void* stream) {
    if (rows <= 0 || n <= 0) return;
    rms_norm_kernel<<<(unsigned) rows, kNormThreads, 0, (cudaStream_t) stream>>>(x, w, eps, n, y);
    check("maya::kernels::rms_norm");
    sync("maya::kernels::rms_norm", stream);
}

void sandwich(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
              float eps, float* res_out, float* pre, void* preq, int64_t n, int64_t rows, void* stream) {
    if (rows <= 0 || n <= 0) return;
    // the quantise needs n a multiple of 32, as quantize_q8_1's own guard has it
    const int quant = preq != nullptr && n % 32 == 0 ? 1 : 0;
    if (n % 32 == 0 && n <= (int64_t) kWideNorm * 8) {
        sandwich_wide_kernel<<<(unsigned) rows, kWideNorm, 0, (cudaStream_t) stream>>>(
            y, xin, post_w, pre_w, eps_post, eps, res_out, pre, (uint8_t*) preq, (int) n, quant);
        check("maya::kernels::sandwich");
        sync("maya::kernels::sandwich", stream);
        return;
    }
    sandwich_kernel<<<(unsigned) rows, kNormThreads, (size_t) n * sizeof(float), (cudaStream_t) stream>>>(
        y, xin, post_w, pre_w, eps_post, eps, res_out, pre, (uint8_t*) preq, n, quant);
    check("maya::kernels::sandwich");
    sync("maya::kernels::sandwich", stream);
}

// The embedding read is the CPU backend's, verbatim: the row dequantised on the host, then the weightless
// RMS-norm fused into it - no kernel, host pointers on every backend (glimmer_linear.hpp's note).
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
        double ss = 0.0;
        for (int64_t i = 0; i < n_embd; ++i) ss += (double) row[i] * (double) row[i];
        const float scale = detail::rms_scale(detail::rms_mean(ss, n_embd), eps);
        float* o = out + (size_t) t * (size_t) n_embd;
        for (int64_t i = 0; i < n_embd; ++i) o[i] = detail::rms_elem(row[i], scale, 1.0f);
    }
}

// ---- GL0.10: the per-token INT8 activation entries.  The quantise is the warp kernel above (bit-exact to
// the CPU's rows); gemv_q_i8 / mmq_i8 run mmv_q_i8_kernel (the bit-exact dot, dot_act_i8); the three fused
// entries are the compositions - as gl0-4's qkv_gate / swiglu / sandwich are - over those two, so a fused
// result is bit for bit the composition's.

void quantize_act_i8(const float* x, void* xq, int64_t n_in, int64_t rows, void* stream) {
    if (rows <= 0 || n_in <= 0 || n_in % 32 != 0) return;
    quantize_act_i8_kernel<<<(unsigned) rows, 32, 0, (cudaStream_t) stream>>>(x, (uint8_t*) xq, n_in, rows);
    check("maya::kernels::quantize_act_i8");
    sync("maya::kernels::quantize_act_i8", stream);
}

void gemv_q_i8(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out,
               int64_t rows, void* stream) {
    require(type, n_in);
    if (rows <= 0) return;
    const int64_t wr = (int64_t) weight_bytes(type, n_in, 1);
    const int64_t xr = (int64_t) act_i8_row_bytes(n_in);
    for (int64_t r0 = 0; r0 < rows; r0 += row_chunk(rows)) {
        const int64_t rc = rows - r0 < row_chunk(rows) ? rows - r0 : row_chunk(rows);
        const int64_t n = rc * n_out;
        const int blocks = (int) ((n + kThreads - 1) / kThreads);
        mmv_q_i8_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
            type, (const uint8_t*) w, (const uint8_t*) xq + (size_t) r0 * (size_t) xr,
            y + (size_t) r0 * (size_t) n_out, n_in, n_out, rc, wr, xr);
        check("maya::kernels::gemv_q_i8");
        sync("maya::kernels::gemv_q_i8", stream);
    }
}

void mmq_i8(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out,
            int64_t rows, void* stream) {
    // The bit-exact form: the same kernel gemv_q_i8 runs (the CPU's mmq_i8 is gemv_q_i8's too).  The
    // tensor-core accelerated MMQ for the wide reads slots in here once a card check has validated it.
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
    // gl0-4's sandwich for the norms and the residual (preq null: it computes pre, quantises nothing), then
    // the per-token quantise of pre.  post_w / pre_w are the weighted norms' weights and are required - as
    // gl0-4's sandwich_kernel has it, a null there is a device deref (the review's C1, the manager's to fix).
    sandwich(y, xin, post_w, pre_w, eps_post, eps, res_out, pre, nullptr, n, rows, stream);
    if (preq != nullptr) quantize_act_i8(pre, preq, n, rows, stream);
}

}  // namespace maya::kernels
