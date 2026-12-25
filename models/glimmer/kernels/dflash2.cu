// models/glimmer/kernels/dflash2.cu - the DFlash-2 drafter's CUDA / HIP backend: ONE source for nvcc
// (sm_75+) and hipcc (wave32), running the same body (dflash2_body.inc) as the CPU backend - the
// convolution's taps, the rope's theta chain, the attention's scores and weighted sum, the selector's
// codebook dot and its probability accumulate in double and round once to f32 exactly as the CPU's
// loops do, the GEMVs / norms / swiglu / head are GL0.4's and GL0.5's GPU entries (the very ones the
// trunk runs), and the attention's softmax IS the body's attn_softmax run over the block's staged
// scores - so a row's bits and an element's op order are the same on every backend.
//
// What is per backend is the launch shape, and it is correctness-first (linear.cu's precedent; the
// MMQ / registry pass and any shared-memory weight staging are a later job, as there): one thread
// per output element for the convolution, one per (row, head) for the norms and the ring, one per
// row for the rope table, one block per (row, query head) for the attention (its scores staged in
// the block's dynamic shared memory - window + block rows doubles, the plan's window fitting with
// room - then the body's serial softmax over them and one thread per output dim accumulating the
// weighted sum in the CPU's key order), one thread per row for the top-k (the CPU's iterative
// selection is the order statistic of its total key - value descending, ties to the lower index -
// and the kernel keeps that list in the thread's local arrays, so top_k stays at the gate's 256),
// and one thread for the selector's walk (its rows chain through the predecessor, so it is serial
// by nature).
//
// THE ROUTE (PLAN-gl-fast-routes.md step 2, under SAGUARO_GLM_MMVQ - off by default, off being today's
// path byte for byte).  The drafter's matrices are quantised and their GEMVs were one thread per
// (row, output) with the weight row's dot in that thread's double - the shape the trunk's gemv_q
// already routes away from.  Now each input is quantised ONCE (q8_1) into the round's scratch and
// every projection reading it goes through maya::kernels::gemv_q (the trunk's routed entry, which
// walks a wide call in row groups); the F32 conv projections and the selector's gate keep the GEMV
// form but run a warp per output in float; and the head call goes through head_q, whose dot is
// routed the same way (step 3).  The drafter only proposes, so the q8_1 rounding is fine (the plan).
//
// Pointer space: device pointers throughout, EXCEPT the target's embedding - df2_embed dequantises
// its rows on the HOST on every backend (linear.hpp's embd_norm precedent, the plan's "Q4_K row
// dequant on the host"; the plan keeps the embedding in host RAM), so it takes host pointers for
// the weights and the tokens here too and copies the gathered rows to the device.  The context's
// taps arrive on the device (the runtime stages and converts them), as do the head's window and
// the round's drafts / probabilities; the class's ring and scratch are cudaMalloc'd.
#include "dflash2.hpp"

#include "head.hpp"

#include "dflash2_body.inc"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmer::kernels {
namespace {

constexpr int64_t kThreads = 256;    ///< threads per block (the linear / head kernels' shape)
constexpr int64_t kTopkMax = 256;    ///< the gate's top-k ceiling (the top-k kernel's local lists)
constexpr int64_t kRankMax = 256;    ///< the gate's rank ceiling (the walk's local vectors)

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void sync(const char* what, void* stream) {
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void* xcuda_malloc(size_t bytes) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess || p == nullptr) {
        std::fprintf(stderr, "glimmer::kernels::Dflash2: cudaMalloc(%zu): %s\n", bytes,
                     cudaGetErrorString(e));
        std::exit(1);
    }
    return p;
}

void xcuda_free(void* p) {
    if (p == nullptr) return;
    const cudaError_t e = cudaFree(p);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glimmer::kernels::Dflash2: cudaFree: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void xcuda_memset(void* p, int v, size_t n) {
    const cudaError_t e = cudaMemset(p, v, n);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glimmer::kernels::Dflash2: cudaMemset(%zu): %s\n", n,
                     cudaGetErrorString(e));
        std::exit(1);
    }
}

void xcuda_memcpy_h2d(void* dst, const void* src, size_t n) {
    const cudaError_t e = cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, nullptr);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glimmer::kernels::Dflash2: cudaMemcpyAsync(%zu): %s\n", n,
                     cudaGetErrorString(e));
        std::exit(1);
    }
    sync("glimmer::kernels::Dflash2", nullptr);
}

// ---- the route (PLAN-gl-fast-routes.md step 2).  The drafter's matrices are quantised, so each of
// their inputs is quantised ONCE (q8_1) into the round's scratch and every projection reading that
// input goes through maya::kernels::gemv_q - the trunk's routed entry, which walks a call wider than
// the decode window in row groups (step 1).  The drafter only proposes, so the q8_1 rounding the route
// brings is fine (the plan).  The switch off (its default) is today's path, byte for byte:
// maya::kernels::gemv on the f32 activations, the weight row's dot in that thread's double.  The F32
// weights keep the GEMV form but run a WARP per output in float (df2_gemv_f32_kernel below) instead of
// a double per thread.

/// The drafter's F32-weight GEMV: one WARP per (row, output) - the lane's strided share of the weight
/// row and of the activation's, the products in f32, the warp's sum by the shuffle tree (offsets 16..1,
/// the tree the norms' reductions in this file use) - where src/kernels/cuda/glimmer_linear.cu's
/// gemv_kernel gives one thread the whole row's dot in double.  Same value up to the accumulation's
/// shape, and the drafter only proposes, so the rounding is fine (the plan).  w is (n_out, n_in)
/// row-major f32; the lane's return is uniform across the warp, so the tree's full mask is safe.
__global__ void df2_gemv_f32_kernel(const float* w, const float* x, float* y, int64_t n_in,
                                    int64_t n_out, int64_t rows) {
    const int64_t warp = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= rows * n_out) return;
    const int64_t r = warp / n_out, o = warp % n_out;
    const float* wr = w + (size_t) o * (size_t) n_in;
    const float* xr = x + (size_t) r * (size_t) n_in;
    float s = 0.0f;
    for (int64_t i = lane; i < n_in; i += 32) s += wr[i] * xr[i];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
    if (lane == 0) y[(size_t) r * (size_t) n_out + (size_t) o] = s;
}

/// The drafter's F32-weight GEMV's launch: 8 warps a block, one warp per (row, output).
void df2_gemv_f32(const float* w, const float* x, float* y, int64_t n_in, int64_t n_out, int64_t rows,
                  void* stream) {
    if (rows <= 0 || n_out <= 0 || n_in <= 0) return;
    const int64_t total = rows * n_out;
    const int warps = 8;
    const int blocks = (int) ((total + warps - 1) / warps);
    df2_gemv_f32_kernel<<<blocks, warps * 32, 0, (cudaStream_t) stream>>>(w, x, y, n_in, n_out, rows);
    check("glimmer::kernels::df2_gemv_f32");
    sync("glimmer::kernels::df2_gemv_f32", stream);
}

// The round's quantised activation's device scratch, per device: grown on demand, never shrunk (the
// glimmer_linear.cu il_scratch pattern - one thread drives a round and every entry device-syncs, so
// the buffer is idle by the next call).  One buffer prices the round's widest input, so every
// projection of the round reuses it.
uint8_t* xq_scratch(std::size_t bytes) {
    static uint8_t* buf[16] = {};
    static std::size_t have[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
    if (have[dev] < bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        buf[dev] = (uint8_t*) p;
        have[dev] = bytes;
    }
    return buf[dev];
}

/// True when this input's projections take the route: the switch on, the type one native_mmvq reads,
/// n_in a multiple of its block, the shape inside native MMVQ's int range, and the round's scratch had.
/// The caller quantises the input once when this is true; false keeps maya::kernels::gemv on the f32
/// activations, exactly as today.
inline bool df2_routes(int type, int64_t n_in, int64_t n_out, const uint8_t* xq) {
    return xq != nullptr && maya::kernels::glm_mmvq_routes(type, n_in, n_out);
}

/// One of the drafter's projections.  A routed input arrives already quantised in `xq`; a null `xq`
/// (or a shape the route refuses) is today's maya::kernels::gemv on the f32 activations.  The F32
/// matrices are not an MMQ route at all - native_mmvq reads no element type - so the SWITCH decides
/// their shape: a warp per output in float when it is on, today's one thread per output in double
/// when it is off.  So the switch decides the whole drafter, as the plan's step 4 asks.
void df2_proj(int type, const void* w, const float* x, const uint8_t* xq, float* y, int64_t n_in,
              int64_t n_out, int64_t rows, void* stream) {
    if (type == kF32) {
        if (maya::kernels::glm_mmvq_on())
            df2_gemv_f32((const float*) w, x, y, n_in, n_out, rows, stream);
        else
            gemv(type, w, x, y, n_in, n_out, rows, stream);   // today's path, byte for byte
        return;
    }
    if (!maya::kernels::glm_mmvq_routes(type, n_in, n_out) || xq == nullptr) {
        gemv(type, w, x, y, n_in, n_out, rows, stream);   // today's path, byte for byte
        return;
    }
    gemv_q(type, w, xq, y, n_in, n_out, rows, stream);
}

}  // namespace

// ---- the gate (the CPU backend's, verbatim - the two agree on every geometry the entries run)

bool dflash2_gate_ok(const DFlash2Geometry& g, std::string& why) {
    if (g.taps.empty()) {
        why = "the drafter names no target tap layers";
        return false;
    }
    {
        std::vector<int> sorted = g.taps;
        std::sort(sorted.begin(), sorted.end());
        if (sorted.front() < 0 || std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            why = "target tap layers must be distinct and nonnegative";
            return false;
        }
    }
    if (g.head_dim < 2 || g.head_dim % 2 != 0 || g.head_dim > kHeadDimMax) {
        why = "head dim must be even in 2..256";
        return false;
    }
    if (g.n_layer < 1 || g.n_layer > 64) {
        why = "the drafter must have 1..64 layers";
        return false;
    }
    if (g.q_heads < 1 || g.kv_heads < 1 || g.q_heads % g.kv_heads != 0) {
        why = "query heads must be a whole multiple of the key/value heads";
        return false;
    }
    if (g.n_embd < 32 || g.n_embd % 32 != 0) {
        why = "hidden must be a positive multiple of 32";
        return false;
    }
    if (g.n_ff < 32 || g.n_ff % 32 != 0) {
        why = "the intermediate must be a positive multiple of 32";
        return false;
    }
    if (g.conv_group < 1 || g.n_embd % g.conv_group != 0) {
        why = "the convolution group must divide hidden";
        return false;
    }
    const int64_t projected = dflash2_conv_stride(g);
    if (projected < 32 || projected % 32 != 0) {
        why = "the convolution's dynamic projection must be a multiple of 32";
        return false;
    }
    if (g.conv_kernel < 1 || g.conv_kernel > g.block) {
        why = "the convolution must have 1..block taps";
        return false;
    }
    if (g.block < 2) {
        why = "the block must have at least 2 rows (the anchor and a mask)";
        return false;
    }
    if (g.window < 1) {
        why = "the sliding window must be positive";
        return false;
    }
    if (g.rank < 1 || g.rank > 256) {
        why = "the selector's rank must be in 1..256";
        return false;
    }
    if (g.top_k < 1 || g.top_k > 256) {
        why = "the selector's top-k must be in 1..256";
        return false;
    }
    if (g.n_embd < (int64_t) g.top_k * (g.top_k + 1)) {
        why = "hidden size is too small for the selector lattice";   // llama.cpp's dflash.cpp check
        return false;
    }
    if (g.vocab <= 0 || g.mask_token < 0 || g.mask_token >= g.vocab) {
        why = "the vocabulary or the mask token is out of range";
        return false;
    }
    if (!(g.rope_theta > 0.0f) || !(g.eps > 0.0f)) {
        why = "the rope theta and the eps must be positive";
        return false;
    }
    return true;
}

// ---- the load-time widening (the plan's "BF16 conv / selector widened to FP16 at load (clamp out
// of range) or FP32 on sm_60/61"): F32 exact, FP16 clamped - the CPU backend's, verbatim, over the
// body's bf16_to_f32, so both backends widen to the same bits.  Host-only (load-time transforms).

void df2_widen_bf16(const uint16_t* src, float* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i) dst[i] = df2::bf16_to_f32(src[i]);
}

void df2_widen_bf16_fp16(const uint16_t* src, uint16_t* dst, int64_t n) {
    for (int64_t i = 0; i < n; ++i)
        dst[i] = maya::kernels::f16_from_f32(detail::clamp_fp16(df2::bf16_to_f32(src[i])));
}

namespace {

// ---- the kernels.  The element bodies are the body's GL_DEVICE functions (conv_elem,
// rope_table_row, norm_rope_head, attn_score, attn_softmax, topk_better, cb_dot, select_score,
// select_prob), so the op order is the CPU's by construction.

__global__ void conv_kernel(const float* x, const float* dyn, int64_t dyn_stride, const float* base,
                            const float* resid, float* out, int64_t rows, int64_t H, int64_t group,
                            int64_t kernel) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * H) return;
    const int64_t r = gid / H, c = gid % H;
    const float v = df2::conv_elem(x, dyn + (size_t) r * (size_t) dyn_stride, base, r, c, H, group,
                                   kernel);
    out[gid] = resid != nullptr ? resid[gid] + v : v;
}

__global__ void rope_table_kernel(const int32_t* pos, int64_t rows, float theta, int64_t rope_dim,
                                  float* table) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    df2::rope_table_row(pos[r], theta, rope_dim, table + (size_t) r * (size_t) rope_dim);
}

__global__ void norm_rope_qk_kernel(const float* q, const float* k, const float* gq, const float* gk,
                                    const float* table, float* qo, float* ko, int64_t rows,
                                    int64_t q_heads, int64_t k_heads, int64_t head_dim, float eps) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * (q_heads + k_heads)) return;
    const int64_t r = gid / (q_heads + k_heads);
    const int64_t h = gid % (q_heads + k_heads);
    float y[kHeadDimMax];
    const float* tab = table + (size_t) r * (size_t) head_dim;
    if (h < q_heads) {
        df2::norm_rope_head(q + ((size_t) r * (size_t) q_heads + (size_t) h) * (size_t) head_dim,
                            gq, eps, tab, y,
                            qo + ((size_t) r * (size_t) q_heads + (size_t) h) * (size_t) head_dim,
                            head_dim);
    } else {
        const int64_t hk = h - q_heads;
        df2::norm_rope_head(k + ((size_t) r * (size_t) k_heads + (size_t) hk) * (size_t) head_dim,
                            gk, eps, tab, y,
                            ko + ((size_t) r * (size_t) k_heads + (size_t) hk) * (size_t) head_dim,
                            head_dim);
    }
}

__global__ void kv_ring_kernel(const float* kin, const float* vin, const float* gk,
                               const int32_t* pos, const float* table, float* kring, float* vring,
                               int64_t slots, int64_t rows, int64_t heads, int64_t head_dim,
                               float eps) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= rows * heads) return;
    const int64_t r = gid / heads, h = gid % heads;
    const int64_t slot = ((int64_t) pos[r]) % slots;
    // the later row wins a slot two rows of the batch share (the CPU loop's order): an earlier row
    // whose slot a later one rewrites writes nothing, so no two threads race on one slot
    for (int64_t r2 = r + 1; r2 < rows; ++r2)
        if (((int64_t) pos[r2]) % slots == slot) return;
    const float* tab = table + (size_t) r * (size_t) head_dim;
    float y[kHeadDimMax], rot[kHeadDimMax];
    df2::norm_rope_head(kin + ((size_t) r * (size_t) heads + (size_t) h) * (size_t) head_dim, gk,
                        eps, tab, y, rot, head_dim);
    const size_t at = ((size_t) h * (size_t) slots + (size_t) slot) * (size_t) head_dim;
    for (int64_t d = 0; d < head_dim; ++d) kring[at + (size_t) d] = rot[(size_t) d];
    const float* vsrc = vin + ((size_t) r * (size_t) heads + (size_t) h) * (size_t) head_dim;
    for (int64_t d = 0; d < head_dim; ++d) vring[at + (size_t) d] = vsrc[(size_t) d];
}

// One block per (row, query head): the scores staged in the block's dynamic shared memory (the
// context's then the block's, masked keys carrying -INFINITY exactly as the CPU's loop does), the
// body's serial softmax over them, then one thread per output dim accumulating the weighted sum in
// the CPU's key order (context first, then the block's - masked keys contribute their 0.0
// probability term as the CPU's loop does).  The bits are the CPU's by construction: the same
// f64 score dots, the same attn_softmax, the same per-d accumulator sequence, rounded once.
__global__ void attention_kernel(const float* q, const float* kring, const float* vring,
                                 const float* kblk, const float* vblk, int64_t s, int64_t slots,
                                 int64_t window, int64_t rows, int64_t q_heads, int64_t kv_heads,
                                 int64_t head_dim, bool causal, float* out) {
    extern __shared__ double sc[];
    const int64_t bid = blockIdx.x;
    if (bid >= rows * q_heads) return;
    const int64_t r = bid / q_heads, h = bid % q_heads;
    const int64_t kvh = h / (q_heads / kv_heads);
    const int64_t p = s + r;
    const int64_t lo = p - window + 1 > 0 ? p - window + 1 : 0;   // j > p - window, j < s
    const int64_t nctx = s - lo;
    const int64_t nkeys = nctx + rows;
    const float* qrow = q + ((size_t) r * (size_t) q_heads + (size_t) h) * (size_t) head_dim;
    const float scale = df2::attn_scale(head_dim);
    for (int64_t jj = (int64_t) threadIdx.x; jj < nctx; jj += blockDim.x) {
        const int64_t j = lo + jj;
        const float* krow =
            kring + ((size_t) kvh * (size_t) slots + (size_t) (j % slots)) * (size_t) head_dim;
        sc[jj] = df2::attn_score(qrow, krow, head_dim, scale);
    }
    for (int64_t j2 = (int64_t) threadIdx.x; j2 < rows; j2 += blockDim.x) {
        const int64_t at = nctx + j2;
        if (causal && j2 > r) {
            sc[at] = -INFINITY;
            continue;
        }
        const float* krow =
            kblk + ((size_t) j2 * (size_t) kv_heads + (size_t) kvh) * (size_t) head_dim;
        sc[at] = df2::attn_score(qrow, krow, head_dim, scale);
    }
    __syncthreads();
    if (threadIdx.x == 0) df2::attn_softmax(sc, nkeys);
    __syncthreads();
    const int64_t d = threadIdx.x;
    if (d >= head_dim) return;
    double acc = 0.0;
    for (int64_t jj = 0; jj < nctx; ++jj) {
        const int64_t j = lo + jj;
        acc += sc[jj] *
               (double) vring[((size_t) kvh * (size_t) slots + (size_t) (j % slots)) *
                                  (size_t) head_dim + (size_t) d];
    }
    for (int64_t j2 = 0; j2 < rows; ++j2) {
        acc += sc[nctx + j2] *
               (double) vblk[((size_t) j2 * (size_t) kv_heads + (size_t) kvh) * (size_t) head_dim +
                             (size_t) d];
    }
    out[((size_t) r * (size_t) q_heads + (size_t) h) * (size_t) head_dim + (size_t) d] = (float) acc;
}

// One thread per row: the CPU's iterative selection (the first free column whatever its value,
// then the best by value-descending / ties-to-lower-index) is the order statistic of that total
// key, and this insertion list is the same order kept in the thread's local arrays - a row of
// -inf logits still yields its columns in index order, as the CPU's does.
__global__ void topk_kernel(const float* logits, int64_t lstride, int64_t n, int64_t rows,
                            int64_t top_k, float* val, int32_t* tok) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row = logits + (size_t) r * (size_t) lstride;
    float lval[kTopkMax];
    int32_t lidx[kTopkMax];
    int64_t cnt = 0;
    for (int64_t i = 0; i < n; ++i) {
        const float v = row[i];
        if (cnt == top_k && !df2::topk_better(v, i, lval[cnt - 1], lidx[cnt - 1])) continue;
        int64_t p = cnt < top_k ? cnt : top_k - 1;
        while (p > 0 && df2::topk_better(v, i, lval[p - 1], lidx[p - 1])) {
            lval[p] = lval[p - 1];
            lidx[p] = lidx[p - 1];
            --p;
        }
        lval[p] = v;
        lidx[p] = (int32_t) i;
        if (cnt < top_k) ++cnt;
    }
    for (int64_t k = 0; k < cnt && k < top_k; ++k) {
        val[(size_t) r * (size_t) top_k + (size_t) k] = lval[(size_t) k];
        tok[(size_t) r * (size_t) top_k + (size_t) k] = lidx[(size_t) k];
    }
}

// One thread for the whole walk: its rows chain through the predecessor (the pick seeds the next
// row's predecessor column), so it is serial by nature - the CPU's loop, verbatim, over the body's
// cb_dot / select_score / select_prob.
__global__ void select_kernel(const float* hp, const float* val, const int32_t* tok,
                              const float* pred_cb, const float* succ_cb, int64_t rank,
                              int64_t top_k, int64_t rows, int32_t prev0, int32_t* out_tok,
                              float* out_prob) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float vp[kRankMax], sc[kTopkMax];
    int32_t prev = prev0;
    for (int64_t i = 0; i < rows; ++i) {
        const float* hpr = hp + (size_t) i * (size_t) rank;
        for (int64_t r = 0; r < rank; ++r)
            vp[(size_t) r] = pred_cb[(size_t) prev * (size_t) rank + (size_t) r] * hpr[r];
        for (int64_t j = 0; j < top_k; ++j) {
            const int32_t t = tok[(size_t) i * (size_t) top_k + (size_t) j];
            sc[(size_t) j] = df2::select_score(val[(size_t) i * (size_t) top_k + (size_t) j],
                                               df2::cb_dot(succ_cb + (size_t) t * (size_t) rank,
                                                           vp, rank));
        }
        int64_t pick = 0;
        for (int64_t j = 1; j < top_k; ++j)
            if (sc[(size_t) j] > sc[(size_t) pick]) pick = j;
        out_tok[i] = tok[(size_t) i * (size_t) top_k + (size_t) pick];
        out_prob[i] = df2::select_prob(sc, top_k, pick);
        prev = out_tok[i];
    }
}

}  // namespace

// ---- the entries.  The API's contracts live in dflash2.hpp; the pointers are this backend's
// (device, the embedding excepted - the file note).

void df2_conv(const float* x, const float* dyn, int64_t dyn_stride, const float* base,
              const float* resid, float* out, int64_t rows, int64_t H, int64_t group, int64_t kernel,
              void* stream) {
    if (rows <= 0) return;
    const int64_t n = rows * H;
    const int blocks = (int) ((n + kThreads - 1) / kThreads);
    conv_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
        x, dyn, dyn_stride, base, resid, out, rows, H, group, kernel);
    check("glimmer::kernels::df2_conv");
    sync("glimmer::kernels::df2_conv", stream);
}

void df2_rope_table(const int32_t* pos, int64_t rows, float theta, int64_t rope_dim, float* table,
                    void* stream) {
    if (rows <= 0) return;
    const int blocks = (int) ((rows + kThreads - 1) / kThreads);
    rope_table_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
        pos, rows, theta, rope_dim, table);
    check("glimmer::kernels::df2_rope_table");
    sync("glimmer::kernels::df2_rope_table", stream);
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk,
                      const float* table, float* qo, float* ko, int64_t rows, int64_t q_heads,
                      int64_t k_heads, int64_t head_dim, float eps, void* stream) {
    if (head_dim > kHeadDimMax)
        throw std::invalid_argument("glimmer::kernels::df2_norm_rope_qk: head_dim above 256 (the "
                                    "gate's ceiling; the kernel's head scratch is stack-sized)");
    if (rows <= 0) return;
    const int64_t n = rows * (q_heads + k_heads);
    const int blocks = (int) ((n + kThreads - 1) / kThreads);
    norm_rope_qk_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
        q, k, gq, gk, table, qo, ko, rows, q_heads, k_heads, head_dim, eps);
    check("glimmer::kernels::df2_norm_rope_qk");
    sync("glimmer::kernels::df2_norm_rope_qk", stream);
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos,
                 const float* table, float* kring, float* vring, int64_t slots, int64_t rows,
                 int64_t heads, int64_t head_dim, float eps, void* stream) {
    if (head_dim > kHeadDimMax)
        throw std::invalid_argument("glimmer::kernels::df2_kv_ring: head_dim above 256 (the "
                                    "gate's ceiling; the kernel's head scratch is stack-sized)");
    if (rows <= 0) return;
    const int64_t n = rows * heads;
    const int blocks = (int) ((n + kThreads - 1) / kThreads);
    kv_ring_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
        kin, vin, gk, pos, table, kring, vring, slots, rows, heads, head_dim, eps);
    check("glimmer::kernels::df2_kv_ring");
    sync("glimmer::kernels::df2_kv_ring", stream);
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk,
                   const float* vblk, int64_t s, int64_t slots, int64_t window, int64_t rows,
                   int64_t q_heads, int64_t kv_heads, int64_t head_dim, bool causal, float* out,
                   void* stream) {
    if (head_dim > kHeadDimMax)
        throw std::invalid_argument("glimmer::kernels::df2_attention: head_dim above 256 (the "
                                    "gate's ceiling; the kernel stages one thread per output dim)");
    if (rows <= 0) return;
    const int64_t nkeys = window + rows;   // the staged scores' ceiling (nctx <= window)
    const int blocks = (int) (rows * q_heads);
    attention_kernel<<<blocks, (int) kThreads, (size_t) nkeys * sizeof(double),
                       (cudaStream_t) stream>>>(q, kring, vring, kblk, vblk, s, slots, window, rows,
                                                q_heads, kv_heads, head_dim, causal, out);
    check("glimmer::kernels::df2_attention");
    sync("glimmer::kernels::df2_attention", stream);
}

void df2_topk(const float* logits, int64_t lstride, int64_t n, int64_t rows, int64_t top_k,
              float* val, int32_t* tok, void* stream) {
    if (top_k > kTopkMax)
        throw std::invalid_argument("glimmer::kernels::df2_topk: top_k above 256 (the gate's "
                                    "ceiling; the kernel keeps its lists in local arrays)");
    if (rows <= 0) return;
    const int blocks = (int) ((rows + kThreads - 1) / kThreads);
    topk_kernel<<<blocks, (int) kThreads, 0, (cudaStream_t) stream>>>(
        logits, lstride, n, rows, top_k, val, tok);
    check("glimmer::kernels::df2_topk");
    sync("glimmer::kernels::df2_topk", stream);
}

void df2_select(const float* hp, const float* val, const int32_t* tok, const float* pred_cb,
                const float* succ_cb, int64_t rank, int64_t top_k, int64_t vocab, int64_t rows,
                int32_t prev0, int32_t* out_tok, float* out_prob, void* stream) {
    (void) vocab;
    if (rank > kRankMax || top_k > kTopkMax)
        throw std::invalid_argument("glimmer::kernels::df2_select: rank / top_k above 256 (the "
                                    "gate's ceiling; the walk's vectors are local arrays)");
    if (rows <= 0) return;
    select_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(hp, val, tok, pred_cb, succ_cb, rank, top_k,
                                                      rows, prev0, out_tok, out_prob);
    check("glimmer::kernels::df2_select");
    sync("glimmer::kernels::df2_select", stream);
}

// The embedding gather runs on the HOST on every backend (linear.hpp's embd_norm precedent): the
// rows dequantised here - the weight's host pointer, the plan's "embedding in host RAM" - and the
// gathered block copied to the device.
void df2_embed(int type, const void* w, const std::int32_t* tokens, int64_t n_embd, int64_t n,
               float* out, void* stream) {
    if (!supported(type))
        throw std::runtime_error("glimmer::kernels: unsupported ggml type " + std::to_string(type));
    if (n <= 0) return;
    const std::size_t wr = weight_bytes(type, n_embd, 1);
    std::vector<float> rows((size_t) n * (size_t) n_embd);
    const uint8_t* wp = (const uint8_t*) w;
    for (int64_t t = 0; t < n; ++t)
        detail::dequant_row(type, wp + (size_t) tokens[t] * wr,
                            rows.data() + (size_t) t * (size_t) n_embd, n_embd);
    const cudaError_t e = cudaMemcpyAsync(out, rows.data(), rows.size() * sizeof(float),
                                          cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glimmer::kernels::df2_embed: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    sync("glimmer::kernels::df2_embed", stream);
}

// ---- the class (the CPU backend's, with the state in the device's pointer space and the small
// host-built buffers - the chunk's and the block's positions - staged through the copies)

Dflash2::Dflash2(const DFlash2Geometry& geom) : g_(geom) {
    std::string why;
    if (!dflash2_gate_ok(g_, why)) throw std::invalid_argument("glimmer::kernels::Dflash2: " + why);
    const int64_t L = g_.n_layer, NKV = g_.kv_heads, HD = g_.head_dim, slots = ring_slots();
    own_ring_ = ring_ = (float*) xcuda_malloc((size_t) L * 2 * (size_t) NKV * (size_t) slots * (size_t) HD *
                                  sizeof(float));
    xcuda_memset(ring_, 0, ring_bytes());
    alloc_scratch();
}

Dflash2::~Dflash2() {
    xcuda_free(own_ring_);
    xcuda_free(scr_);
    xcuda_free(toptok_);
    xcuda_free(pos_);
}

void Dflash2::alloc_scratch() {
    const ScratchPlan p = scratch_plan(g_);
    scr_ = (float*) xcuda_malloc(scratch_floats(p) * sizeof(float));
    toptok_ = (int32_t*) xcuda_malloc((size_t) (g_.block - 1) * (size_t) g_.top_k * sizeof(int32_t));
    pos_ = (int32_t*) xcuda_malloc((size_t) std::max<int64_t>(kCtxChunk, g_.block) *
                                   sizeof(int32_t));
    float* q = scr_;
    ctx_a_ = q;  q += p.ctx_a;
    ctx_k_ = q;  q += p.ctx_k;
    ctx_v_ = q;  q += p.ctx_v;
    ctx_tab_ = q;  q += p.ctx_tab;
    inpL_ = q;  q += p.inpL;
    xn_ = q;  q += p.xn;
    xn2_ = q;  q += p.xn2;
    dyn_ = q;  q += p.dyn;
    q_ = q;  q += p.q;
    k_ = q;  q += p.k;
    qn_ = q;  q += p.qn;
    kblk_ = q;  q += p.kblk;
    v_ = q;  q += p.v;
    ao_ = q;  q += p.ao;
    o_ = q;  q += p.o;
    gate_ = q;  q += p.gate;
    up_ = q;  q += p.up;
    act_ = q;  q += p.act;
    mlp_ = q;  q += p.mlp;
    tab_ = q;  q += p.tab;
    hp_ = q;  q += p.hp;
    topval_ = q;
    scratch_bytes_ = scratch_floats(p) * sizeof(float) +
                     (size_t) ((g_.block - 1) * g_.top_k + std::max<int64_t>(kCtxChunk, g_.block)) *
                         sizeof(std::int32_t);
}

void Dflash2::reset() { have_ctx_ = 0; }

void Dflash2::use_ring(float* ring) { ring_ = ring != nullptr ? ring : own_ring_; }

void Dflash2::bind_weights(const DFlash2Weights& w) {
    const int64_t L = g_.n_layer;
    if (!supported(w.matrix_type))
        throw std::runtime_error("glimmer::kernels::Dflash2: unsupported matrix ggml type " +
                                 std::to_string(w.matrix_type));
    if (w.fc == nullptr || w.enc_norm == nullptr || w.out_norm == nullptr || w.sel_hidden == nullptr ||
        w.pred_cb == nullptr || w.succ_cb == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2: a weight is missing");
    if ((int64_t) w.q.size() != L || (int64_t) w.k.size() != L || (int64_t) w.v.size() != L ||
        (int64_t) w.o.size() != L || (int64_t) w.gate.size() != L || (int64_t) w.up.size() != L ||
        (int64_t) w.down.size() != L || (int64_t) w.attn_norm.size() != L ||
        (int64_t) w.ffn_norm.size() != L || (int64_t) w.q_norm.size() != L ||
        (int64_t) w.k_norm.size() != L || (int64_t) w.attn_conv_proj.size() != L ||
        (int64_t) w.ffn_conv_proj.size() != L || (int64_t) w.attn_conv_base.size() != L ||
        (int64_t) w.ffn_conv_base.size() != L)
        throw std::runtime_error(
            "glimmer::kernels::Dflash2: the per-layer weight counts disagree with the geometry");
    for (int64_t l = 0; l < L; ++l) {
        const bool null = w.q[l] == nullptr || w.k[l] == nullptr || w.v[l] == nullptr ||
                          w.o[l] == nullptr || w.gate[l] == nullptr || w.up[l] == nullptr ||
                          w.down[l] == nullptr || w.attn_norm[l] == nullptr || w.ffn_norm[l] == nullptr ||
                          w.q_norm[l] == nullptr || w.k_norm[l] == nullptr ||
                          w.attn_conv_proj[l] == nullptr || w.ffn_conv_proj[l] == nullptr ||
                          w.attn_conv_base[l] == nullptr || w.ffn_conv_base[l] == nullptr;
        if (null)
            throw std::runtime_error("glimmer::kernels::Dflash2: a layer-" + std::to_string(l) +
                                     " weight is missing");
    }
    w_ = w;
}

void Dflash2::bind_target(int embd_type, const void* embd) {
    if (!supported(embd_type))
        throw std::runtime_error("glimmer::kernels::Dflash2: unsupported embedding ggml type " +
                                 std::to_string(embd_type));
    if (embd == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2: the target embedding is not bound");
    embd_type_ = embd_type;
    embd_ = embd;
}

void Dflash2::context(const float* taps, int64_t n, int64_t pos0) {
    if (w_.fc == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2::context: weights not bound");
    if (n < 0) throw std::invalid_argument("glimmer::kernels::Dflash2::context: n is negative");
    if (n == 0) return;
    const int64_t N = g_.n_embd, NKV = g_.kv_heads, HD = g_.head_dim, L = g_.n_layer;
    const int64_t slots = ring_slots(), tap_n = (int64_t) g_.taps.size() * N;
    // The chunk's quantised activations (step 2): the taps rows and the encoder output are each
    // quantised once into this scratch, and the fc and the per-layer K / V read that one buffer.
    // The scratch is only had when the route is on, so the switch off costs no allocation either.
    uint8_t* const xq = maya::kernels::glm_mmvq_on()
                            ? xq_scratch((size_t) kCtxChunk * q8_1_row_bytes(std::max<int64_t>(tap_n, N)))
                            : nullptr;
    std::vector<std::int32_t> host_pos((size_t) kCtxChunk);
    for (int64_t r0 = 0; r0 < n; r0 += kCtxChunk) {
        const int64_t m = std::min<int64_t>(kCtxChunk, n - r0);
        for (int64_t i = 0; i < m; ++i) host_pos[(size_t) i] = (int32_t) (pos0 + r0 + i);
        xcuda_memcpy_h2d(pos_, host_pos.data(), (size_t) m * sizeof(std::int32_t));
        df2_rope_table(pos_, m, g_.rope_theta, HD, ctx_tab_, nullptr);
        const bool fc_r = df2_routes(w_.matrix_type, tap_n, N, xq);
        if (fc_r) quantize_q8_1(taps + (size_t) r0 * (size_t) tap_n, xq, tap_n, m, nullptr);
        df2_proj(w_.matrix_type, w_.fc, taps + (size_t) r0 * (size_t) tap_n, fc_r ? xq : nullptr,
                 ctx_a_, tap_n, N, m, nullptr);
        rms_norm(ctx_a_, w_.enc_norm, g_.eps, N, m, ctx_a_, nullptr);
        // the per-layer K and V read the encoder output: quantise it once, then both read that buffer
        const bool kv_r = df2_routes(w_.matrix_type, N, NKV * HD, xq);
        if (kv_r) quantize_q8_1(ctx_a_, xq, N, m, nullptr);
        for (int64_t l = 0; l < L; ++l) {
            df2_proj(w_.matrix_type, w_.k[l], ctx_a_, kv_r ? xq : nullptr, ctx_k_, N, NKV * HD, m,
                     nullptr);
            df2_proj(w_.matrix_type, w_.v[l], ctx_a_, kv_r ? xq : nullptr, ctx_v_, N, NKV * HD, m,
                     nullptr);
            float* kr = ring_ + (size_t) l * 2 * (size_t) NKV * (size_t) slots * (size_t) HD;
            float* vr = kr + (size_t) NKV * (size_t) slots * (size_t) HD;
            df2_kv_ring(ctx_k_, ctx_v_, w_.k_norm[l], pos_, ctx_tab_, kr, vr, slots, m, NKV, HD,
                        g_.eps, nullptr);
        }
    }
    have_ctx_ = std::max(have_ctx_, pos0 + n);
}

void Dflash2::block(const float* taps, int64_t n_new, int64_t pos0, int32_t anchor, float* fn) {
    if (w_.fc == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2::block: weights not bound");
    if (embd_ == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2::block: the target embedding is not bound");
    if (n_new < 0)
        throw std::invalid_argument("glimmer::kernels::Dflash2::block: n_new is negative");
    if (fn == nullptr)
        throw std::invalid_argument("glimmer::kernels::Dflash2::block: fn is null");
    if (n_new > 0) context(taps, n_new, pos0);
    const int64_t N = g_.n_embd, I = g_.n_ff, L = g_.n_layer, NH = g_.q_heads, NKV = g_.kv_heads;
    const int64_t HD = g_.head_dim, B = g_.block, projected = dflash2_conv_stride(g_);
    const int64_t groups = N / g_.conv_group;
    const int64_t s = pos0 + n_new;
    // The block's quantised activations (step 2): xn2_, the attention output and the SwiGLU's act are
    // each quantised once into this scratch and every projection reading them goes through the routed
    // gemv_q - q, k and v read xn2_ after the attention prepare convolution (one quantise, three
    // projections), gate and up read it again after the FFN prepare convolution rewrote it (a second
    // quantise), the o projection reads ao_ and the down reads act_.  The route off (the default) is
    // today's path, byte for byte.
    uint8_t* const xq = maya::kernels::glm_mmvq_on()
                            ? xq_scratch((size_t) B *
                                         q8_1_row_bytes(std::max<int64_t>(N, std::max<int64_t>(I, NH * HD))))
                            : nullptr;
    std::vector<std::int32_t> toks((size_t) B);
    block_tokens(g_, anchor, toks.data());
    df2_embed(embd_type_, embd_, toks.data(), N, B, inpL_, nullptr);
    std::vector<std::int32_t> host_pos((size_t) B);
    for (int64_t i = 0; i < B; ++i) host_pos[(size_t) i] = (int32_t) (s + i);
    xcuda_memcpy_h2d(pos_, host_pos.data(), (size_t) B * sizeof(std::int32_t));
    df2_rope_table(pos_, B, g_.rope_theta, HD, tab_, nullptr);
    const int64_t slots = ring_slots();
    for (int64_t l = 0; l < L; ++l) {
        float* kr = ring_ + (size_t) l * 2 * (size_t) NKV * (size_t) slots * (size_t) HD;
        float* vr = kr + (size_t) NKV * (size_t) slots * (size_t) HD;
        rms_norm(inpL_, w_.attn_norm[l], g_.eps, N, B, xn_, nullptr);
        df2_proj(kF32, w_.attn_conv_proj[l], xn_, nullptr, dyn_, N, projected, B, nullptr);
        df2_conv(xn_, dyn_, projected, w_.attn_conv_base[l], nullptr, xn2_, B, N, g_.conv_group,
                 g_.conv_kernel, nullptr);
        // q, k, v read xn2_ - the attention prepare convolution's output - so it is quantised once
        // here and the three read that one buffer
        const bool qkv_r = df2_routes(w_.matrix_type, N, NH * HD, xq);
        if (qkv_r) quantize_q8_1(xn2_, xq, N, B, nullptr);
        df2_proj(w_.matrix_type, w_.q[l], xn2_, qkv_r ? xq : nullptr, q_, N, NH * HD, B, nullptr);
        df2_proj(w_.matrix_type, w_.k[l], xn2_, qkv_r ? xq : nullptr, k_, N, NKV * HD, B, nullptr);
        df2_proj(w_.matrix_type, w_.v[l], xn2_, qkv_r ? xq : nullptr, v_, N, NKV * HD, B, nullptr);
        df2_norm_rope_qk(q_, k_, w_.q_norm[l], w_.k_norm[l], tab_, qn_, kblk_, B, NH, NKV, HD,
                         g_.eps, nullptr);
        df2_attention(qn_, kr, vr, kblk_, v_, s, slots, g_.window, B, NH, NKV, HD, g_.causal, ao_,
                      nullptr);
        const bool o_r = df2_routes(w_.matrix_type, NH * HD, N, xq);
        if (o_r) quantize_q8_1(ao_, xq, NH * HD, B, nullptr);
        df2_proj(w_.matrix_type, w_.o[l], ao_, o_r ? xq : nullptr, o_, NH * HD, N, B, nullptr);
        df2_conv(o_, dyn_ + (size_t) g_.conv_kernel * (size_t) groups, projected,
                 w_.attn_conv_base[l] + (size_t) N * (size_t) g_.conv_kernel, inpL_, inpL_, B, N,
                 g_.conv_group, g_.conv_kernel, nullptr);
        rms_norm(inpL_, w_.ffn_norm[l], g_.eps, N, B, xn_, nullptr);
        df2_proj(kF32, w_.ffn_conv_proj[l], xn_, nullptr, dyn_, N, projected, B, nullptr);
        df2_conv(xn_, dyn_, projected, w_.ffn_conv_base[l], nullptr, xn2_, B, N, g_.conv_group,
                 g_.conv_kernel, nullptr);
        // gate and up read xn2_ again - the FFN prepare convolution rewrote it - so it is quantised
        // again here and the two read that one buffer
        const bool gu_r = df2_routes(w_.matrix_type, N, I, xq);
        if (gu_r) quantize_q8_1(xn2_, xq, N, B, nullptr);
        df2_proj(w_.matrix_type, w_.gate[l], xn2_, gu_r ? xq : nullptr, gate_, N, I, B, nullptr);
        df2_proj(w_.matrix_type, w_.up[l], xn2_, gu_r ? xq : nullptr, up_, N, I, B, nullptr);
        swiglu(gate_, up_, act_, nullptr, I, B, nullptr);
        const bool d_r = df2_routes(w_.matrix_type, I, N, xq);
        if (d_r) quantize_q8_1(act_, xq, I, B, nullptr);
        df2_proj(w_.matrix_type, w_.down[l], act_, d_r ? xq : nullptr, mlp_, I, N, B, nullptr);
        df2_conv(mlp_, dyn_ + (size_t) g_.conv_kernel * (size_t) groups, projected,
                 w_.ffn_conv_base[l] + (size_t) N * (size_t) g_.conv_kernel, inpL_, inpL_, B, N,
                 g_.conv_group, g_.conv_kernel, nullptr);
    }
    rms_norm(inpL_, w_.out_norm, g_.eps, N, B, fn, nullptr);
    have_ctx_ = std::max(have_ctx_, s);
}

void Dflash2::select(const float* fn, int32_t anchor, const DFlash2Head& hd, int32_t* drafts,
                     float* probs) {
    if (w_.sel_hidden == nullptr)
        throw std::runtime_error("glimmer::kernels::Dflash2::select: weights not bound");
    if (fn == nullptr || hd.win == nullptr || hd.w == nullptr || drafts == nullptr || probs == nullptr)
        throw std::invalid_argument("glimmer::kernels::Dflash2::select: a pointer is null");
    if (hd.vocab != g_.vocab)
        throw std::invalid_argument(
            "glimmer::kernels::Dflash2::select: the head's vocabulary disagrees with the geometry");
    if (hd.width < 1)
        throw std::invalid_argument("glimmer::kernels::Dflash2::select: the window width is below 1");
    const int64_t N = g_.n_embd, B = g_.block, R = g_.rank, TK = g_.top_k;
    const float* rows = fn + N;   // the block's mask rows 1..B-1
    // The head and the selector's gate are this round's last two matrices (PLAN-gl-fast-routes.md
    // steps 2 and 3).  The head's weight is quantised like the drafter's own, so its input is
    // quantised once and head_q - the routed entry - reads it; a shape the route refuses, and the
    // switch off (the default), keep today's head() on the f32 activations, byte for byte.  The
    // selector's gate is F32: it takes the warp-per-output GEMV when the route is on.
    uint8_t* const hxq = maya::kernels::glm_mmvq_on()
                             ? xq_scratch((size_t) (B - 1) * q8_1_row_bytes(N))
                             : nullptr;
    const bool h_r = df2_routes(hd.type, N, hd.vocab, hxq);
    if (h_r) {
        quantize_q8_1(rows, hxq, N, B - 1, nullptr);
        head_q(hd.type, hd.w, hxq, hd.win, N, hd.vocab, B - 1, hd.width, 0, hd.vocab, hd.logit_scale,
               hd.softcap, nullptr);
    } else {
        head(hd.type, hd.w, rows, hd.win, N, hd.vocab, B - 1, hd.width, 0, hd.vocab, hd.logit_scale,
             hd.softcap, nullptr);
    }
    df2_topk(hd.win, hd.width * hd.vocab, hd.vocab, B - 1, TK, topval_, toptok_, nullptr);
    df2_proj(kF32, w_.sel_hidden, rows, nullptr, hp_, N, R, B - 1, nullptr);
    df2_select(hp_, topval_, toptok_, w_.pred_cb, w_.succ_cb, R, TK, hd.vocab, B - 1, anchor, drafts,
               probs, nullptr);
}

void Dflash2::draft(const float* taps, int64_t n_new, int64_t pos0, int32_t anchor,
                    const DFlash2Head& hd, int32_t* drafts, float* probs) {
    // the round's final-norm buffer: this backend's pointer space is the device's, so the
    // composition stages it there (a malloc per round - correctness-first, as everywhere here)
    float* fn = (float*) xcuda_malloc((size_t) g_.block * (size_t) g_.n_embd * sizeof(float));
    block(taps, n_new, pos0, anchor, fn);
    select(fn, anchor, hd, drafts, probs);
    xcuda_free(fn);
}

}  // namespace glimmer::kernels