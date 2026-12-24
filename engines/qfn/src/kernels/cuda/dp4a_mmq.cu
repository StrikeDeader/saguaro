// src/kernels/cuda/dp4a_mmq.cu - the Pascal int8 dp4a tiles for the prompt path's routed experts
// (SAGUARO_MMQ_DP4A=1, include/saguaro_qfn/kernels/dp4a_mmq.hpp).
//
// One launch per expert group, the same shapes and tables mmq::Context::run uses (the gathered GGUF blocks or the
// SAGUARO_MMQ_DIRECT pointer table, the per-expert bounds and the ids scatter): a block owns TILE_ROWS weight rows
// against TILE_TOK activation rows of one expert and one K-quant block (or one Q5_1/Q8_0 block) of K per iteration.
// The token's 36-byte q8_1 blocks for the iteration are staged in shared memory once for all 64 rows, every lane
// owns one token, each warp walks 8 weight rows, and the products run through the header's block walks - dp4a
// chains in int32, FP32 per-sub-block scales - so the numbers are the header's, which the CPU test
// (src/kernels/dp4a_tile_parity.cpp) pins.  Weights are read once per 32 tokens; that is the whole point against
// the per-row FP16 dequant path this replaces on a P40.
#include "saguaro_qfn/kernels/dp4a_mmq.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#if defined(__HIPCC__)   // the dp4a tiles are CUDA-only (the P40's path); the HIP build compiles stubs
namespace strata::kernels::dp4a {
bool active() { return false; }
bool supported(int) { return false; }
bool shape_ok(int, int64_t) { return false; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int64_t, void*) {}
void quantize_scatter(const float*, const int32_t*, const int32_t*, void*, int, int64_t, int64_t, int64_t, int,
                      int64_t, void*) {}
void run(const Launch&, void*) {}
}  // namespace strata::kernels::dp4a
#else

// The strides below walk GGML's own blocks, so the CUDA build pins the header's block-byte table against the
// ggml-common.h structs at compile time - the assert that a wrong Q5_K size (176, not 208) should trip.
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

static_assert(sizeof(block_q4_K) == (size_t) strata::kernels::dp4a::block_bytes(strata::kernels::dp4a::KIND_Q4_K),
              "dp4a Q4_K block bytes disagree with ggml-common.h");
static_assert(sizeof(block_q5_K) == (size_t) strata::kernels::dp4a::block_bytes(strata::kernels::dp4a::KIND_Q5_K),
              "dp4a Q5_K block bytes disagree with ggml-common.h");
static_assert(sizeof(block_q6_K) == (size_t) strata::kernels::dp4a::block_bytes(strata::kernels::dp4a::KIND_Q6_K),
              "dp4a Q6_K block bytes disagree with ggml-common.h");
static_assert(sizeof(block_q5_1) == (size_t) strata::kernels::dp4a::block_bytes(strata::kernels::dp4a::KIND_Q5_1),
              "dp4a Q5_1 block bytes disagree with ggml-common.h");
static_assert(sizeof(block_q8_0) == (size_t) strata::kernels::dp4a::block_bytes(strata::kernels::dp4a::KIND_Q8_0),
              "dp4a Q8_0 block bytes disagree with ggml-common.h");

namespace strata::kernels::dp4a {

namespace {

constexpr int pad512(int64_t n) { return (int) ((n + 511) / 512 * 512); }   // mmq::pad512, kept local

int64_t blck(int kind) { return (kind == dp4a::KIND_Q5_1 || kind == dp4a::KIND_Q8_0) ? QK_G1 : QK_KV; }
int64_t row_bytes(int kind, int64_t cols) { return cols / blck(kind) * block_bytes(kind); }
int64_t q8_row_bytes(int64_t cols) { return (int64_t) pad512(cols) / QK_G1 * Q81_BYTES; }

int kind_of(int type) {
    switch ((ggml_type) type) {
        case GGML_TYPE_Q4_K: return dp4a::KIND_Q4_K;
        case GGML_TYPE_Q5_K: return dp4a::KIND_Q5_K;
        case GGML_TYPE_Q6_K: return dp4a::KIND_Q6_K;
        case GGML_TYPE_Q5_1: return dp4a::KIND_Q5_1;
        case GGML_TYPE_Q8_0: return dp4a::KIND_Q8_0;
        default: return -1;
    }
}

// ---- quantize: float rows to THIS path's q8_1 rows (the header's block bytes, padded to pad512 values) ----

// thread = (row, block); blocks past cols are the zeros the GEMM's clamp never reads but that keep the buffer
// deterministic.  Row i reads row ids[i] (identity when ids is null).
__global__ void quantize_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, uint8_t* __restrict__ xq,
                                int64_t cols, int64_t ld, int64_t rows, int64_t pad) {
    const int64_t nb = pad / QK_G1;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * nb) return;
    const int64_t row = i / nb, b = i % nb;
    uint8_t* out = xq + row * nb * Q81_BYTES + b * Q81_BYTES;
    if (b * QK_G1 >= cols) {
        for (int k = 0; k < Q81_BYTES; ++k) out[k] = 0;
        return;
    }
    const float* src = x + (int64_t) (ids ? ids[row] : row) * ld + b * QK_G1;
    float vals[QK_G1];
#pragma unroll
    for (int k = 0; k < QK_G1; ++k) vals[k] = src[k];
    q81_block(vals, out);
}

// token rows quantized once, written to their k_used expert-order rows (row slot[t * k_used + u] gets row t).
__global__ void quantize_scatter_kernel(const float* __restrict__ x, const int32_t* __restrict__ slot,
                                        uint8_t* __restrict__ xq, int64_t cols, int64_t ld, int64_t tokens,
                                        int k_used, int64_t pad) {
    const int64_t nb = pad / QK_G1;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tokens * nb) return;
    const int64_t t = i / nb, b = i % nb;
    uint8_t blk[Q81_BYTES];
    if (b * QK_G1 >= cols) {
        for (int k = 0; k < Q81_BYTES; ++k) blk[k] = 0;
    } else {
        const float* src = x + t * ld + b * QK_G1;
        float vals[QK_G1];
#pragma unroll
        for (int k = 0; k < QK_G1; ++k) vals[k] = src[k];
        q81_block(vals, blk);
    }
    for (int u = 0; u < k_used; ++u) {
        const int32_t r = slot[t * k_used + u];
        uint8_t* out = xq + (int64_t) r * nb * Q81_BYTES + b * Q81_BYTES;
#pragma unroll
        for (int k = 0; k < Q81_BYTES; ++k) out[k] = blk[k];
    }
}

// ---- the tile GEMM ----
template <int KIND>
__global__ void __launch_bounds__(256) tile_kernel(
        const uint8_t* __restrict__ w, Tab tab, bool use_tab, size_t expert_bytes,
        int64_t row_bytes, int64_t w_rows, int64_t w_cols, const int32_t* __restrict__ bounds,
        const int32_t* __restrict__ ids, const uint8_t* __restrict__ xq, float* __restrict__ dst, int64_t ld_dst,
        int64_t xq_stride) {
    constexpr int VPI = (KIND == dp4a::KIND_Q4_K || KIND == dp4a::KIND_Q5_K || KIND == dp4a::KIND_Q6_K) ? QK_KV : QK_G1;
    constexpr int NB = VPI / QK_G1;                    // activation blocks staged per iteration
    constexpr int KB = block_bytes(KIND);              // weight block bytes (asserted against ggml-common.h above)
    constexpr int STAGE_BYTES = TILE_TOK * NB * Q81_BYTES;
    constexpr int ROWS_W = TILE_ROWS / 8;              // weight rows per warp (8 warps)

    __shared__ __align__(16) uint8_t stage[2][STAGE_BYTES];

    const int e = blockIdx.y;
    const int col_low = bounds[e], col_high = bounds[e + 1];
    if (col_low >= col_high) return;
    const int tok0 = col_low + blockIdx.z * TILE_TOK;
    if (tok0 >= col_high) return;
    const int row0 = blockIdx.x * TILE_ROWS;
    const int64_t row_room = w_rows - row0;
    const int nrow = (int) (row_room < TILE_ROWS ? row_room : TILE_ROWS);
    if (nrow <= 0) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int j = tok0 + lane;
    const bool live = j < col_high;

    // the table comes IN as a kernel parameter (by value, issue #13): expert_base reads tab.p[e] from parameter
    // space, never through a pointer into the host's memory
    const uint8_t* base = expert_base(w, tab, use_tab, e, expert_bytes);

    float acc[ROWS_W];
#pragma unroll
    for (int r = 0; r < ROWS_W; ++r) acc[r] = 0.0f;

    const int64_t niter = w_cols / VPI;
    // A 36-byte q8_1 block is 4-byte but NOT 16-byte aligned once row-blocked, so the stage copies 32-bit words
    // (9 a block).  The source and the stage hold the same 36-byte-blocked layout, so a word maps at the same
    // in-token word index on both sides.
    const auto stage_load = [&](int64_t it, int buf) {
        constexpr int WPT = NB * Q81_BYTES / 4;         // words a token stages
        constexpr int WORDS = STAGE_BYTES / 4;
        const int row_hi = col_high - 1;
        for (int i = tid; i < WORDS; i += 256) {
            const int tok = i / WPT, w = i % WPT;
            const int r = tok0 + tok <= row_hi ? tok0 + tok : row_hi;
            reinterpret_cast<uint32_t*>(&stage[buf][tok * NB * Q81_BYTES])[w] =
                reinterpret_cast<const uint32_t*>(xq + (int64_t) r * xq_stride + it * NB * Q81_BYTES)[w];
        }
    };

    stage_load(0, 0);
    for (int64_t it = 0; it < niter; ++it) {
        const int buf = (int) (it & 1);
        __syncthreads();
        if (it + 1 < niter) stage_load(it + 1, buf ^ 1);
        const int64_t woff = it * KB;
        for (int r = 0; r < ROWS_W && warp * ROWS_W + r < nrow; ++r) {
            if (!live) break;
            const uint8_t* wr = base + (int64_t) (row0 + warp * ROWS_W + r) * row_bytes + woff;
            block_walk(KIND, wr, &stage[buf][lane * NB * Q81_BYTES], acc[r]);
        }
    }

    if (live) {
        const int64_t drow = (int64_t) (ids ? ids[j] : j) * ld_dst;
        for (int r = 0; r < ROWS_W && warp * ROWS_W + r < nrow; ++r) dst[drow + row0 + warp * ROWS_W + r] = acc[r];
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dp4a mmq: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool supported(int t) { return kind_of(t) >= 0; }

bool shape_ok(int t, int64_t cols) {
    const int k = kind_of(t);
    if (k < 0) return false;
    return k == dp4a::KIND_Q5_1 || k == dp4a::KIND_Q8_0 ? cols % QK_G1 == 0 : cols % QK_KV == 0;
}

void quantize(const float* x, const int32_t* ids, void* xq, int t, int64_t cols, int64_t ld, int64_t rows,
              int64_t pad, void* stream) {
    (void) t;   // the q8_1 rows do not depend on the weight type (llama.cpp's MMQ quantizer is type-aware only
                // for FP4); the same bytes serve every covered type
    if (rows <= 0) return;
    const int64_t thr = rows * (pad / QK_G1);
    const int block = 256;
    quantize_kernel<<<(unsigned) ((thr + block - 1) / block), block, 0, (cudaStream_t) stream>>>(
        x, ids, (uint8_t*) xq, cols, ld, rows, pad);
    ck(cudaGetLastError(), "quantize (dp4a)");
}

void quantize_scatter(const float* x, const int32_t* slot, const int32_t* src, void* xq, int t, int64_t cols,
                      int64_t ld, int64_t tokens, int k_used, int64_t pad, void* stream) {
    (void) src;   // the scatter reads x token-major; slot is the inverse mapping, as upstream's
    (void) t;
    if (tokens <= 0 || k_used <= 0) return;
    const int64_t thr = tokens * (pad / QK_G1);
    const int block = 256;
    quantize_scatter_kernel<<<(unsigned) ((thr + block - 1) / block), block, 0, (cudaStream_t) stream>>>(
        x, slot, (uint8_t*) xq, cols, ld, tokens, k_used, pad);
    ck(cudaGetLastError(), "quantize_scatter (dp4a)");
}

void run(const Launch& l, void* stream) {
    const int kind = kind_of(l.type);
    if (kind < 0 || l.n <= 0 || l.max_rows <= 0) return;
    const int64_t rb = row_bytes(kind, l.w_cols);
    const dim3 grid((unsigned) ((l.w_rows + TILE_ROWS - 1) / TILE_ROWS), (unsigned) l.n,
                    (unsigned) ((l.max_rows + TILE_TOK - 1) / TILE_TOK));
    const int64_t xs = q8_row_bytes(l.w_cols);
    const cudaStream_t s = (cudaStream_t) stream;
#define STRATA_DP4A_RUN(K)                                                                        \
    tile_kernel<K><<<grid, 256, 0, s>>>((const uint8_t*) l.w, l.tab, l.has_tab, l.expert_bytes,   \
                                        rb, l.w_rows, l.w_cols, l.bounds, l.ids,                   \
                                        (const uint8_t*) l.xq, l.dst, l.ld_dst, xs)
    switch (kind) {
        case dp4a::KIND_Q4_K: STRATA_DP4A_RUN(dp4a::KIND_Q4_K); break;
        case dp4a::KIND_Q5_K: STRATA_DP4A_RUN(dp4a::KIND_Q5_K); break;
        case dp4a::KIND_Q6_K: STRATA_DP4A_RUN(dp4a::KIND_Q6_K); break;
        case dp4a::KIND_Q5_1: STRATA_DP4A_RUN(dp4a::KIND_Q5_1); break;
        default:              STRATA_DP4A_RUN(dp4a::KIND_Q8_0); break;
    }
#undef STRATA_DP4A_RUN
    ck(cudaGetLastError(), "dp4a tile");
}

// SAGUARO_MMQ_DP4A=1 (opt-in, KL-bounded: the path changes bits, tools/qfn/kl.py judges it; it never joins an
// exact arch-default table).  Every visible CUDA card must be compute capability 6.x: one process, one decision,
// pf_wmma's rule.  Logged once when first taken.
bool active() {
    static const bool on = [] {
        const char* v = std::getenv("SAGUARO_MMQ_DP4A");
        if (v == nullptr || v[0] != '1') return false;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return false;
        for (int d = 0; d < n; ++d) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess || major != 6)
                return false;
        }
        std::fprintf(stderr, "saguaro: prompt expert products on int8 dp4a tiles (SAGUARO_MMQ_DP4A=1): "
                             "Q4_K / Q5_K / Q6_K / Q5_1 / Q8_0, q8_1 activations, Pascal only\n");
        return true;
    }();
    return on;
}

}  // namespace strata::kernels::dp4a
#endif
