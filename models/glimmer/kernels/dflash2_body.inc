// models/glimmer/kernels/dflash2_body.inc - the DFlash-2 drafter's computation in ONE body, shared
// by the CPU backend (dflash2_cpu.cpp) and the CUDA / HIP kernels (dflash2.cu): every function here
// is portable C++, GL_DEVICE makes it host + device under nvcc / hipcc and a plain inline under
// g++, so a row's bits and an element's op order are the same on every backend.  Included exactly
// once per translation unit, after dflash2.hpp (which reaches linear.hpp); it in turn includes
// linear_body.inc once (the GEMV dots, the norms' op order, the block decodes, the fp16 bits -
// GL0.4's and GL0.5's body, so the drafter's GEMVs and norms ARE the trunk's).  Its last section
// is the host-side halves both backends share - the scratch plan and the block's tokens - plain
// C++ the devices never run, kept here so the two backends cannot price the class's state
// differently.
//
// The op order mirrors tools/glimmer/ref.py and llama.cpp 3cf03257's src/models/dflash.cpp: the
// attention's scores, softmax and weighted sum accumulate in double and round once to f32 (ref.py's
// attention), the convolution's taps and the selector's codebook dot accumulate in double and round
// once (the family's reduction rule), the rope is ref.py's incremental f32 theta chain with the f64
// trig rounded once per pair, and the conv / norm / rope element ops are ggml's f32 ones.  The
// GEMVs are GL0.4's gemv (f32 products in double, rounded once), so the drafter's matrices run the
// trunk's arithmetic.
//
// The convolution's shift, the ring's slot arithmetic and the selector's walk rule are QFN's
// Dflash2Drafter's (engines/qfn's core/dflash2.cpp + kernels/cuda/dflash2.cu - the Flash-Next /
// Qwen4 packs' drafter, generalised to this geometry); the graph itself is llama.cpp's dflash.cpp
// (MIT, the pinned 3cf03257), which the parity test runs against.

#include "saguaro/kernels/msvc_builtins.hpp"
#include "saguaro/kernels/glimmer_linear_body.inc"

// gl0-4-shared moved the linear body to the shared lane (maya::kernels::detail, GLM_LINEAR_DEVICE); the
// drafter's body keeps its GL_DEVICE marker and its detail:: calls through this bridge.
#ifndef GL_DEVICE
#define GL_DEVICE GLM_LINEAR_DEVICE
#endif
namespace glimmer::kernels::detail {
using maya::kernels::detail::clamp_fp16;
using maya::kernels::detail::dequant_row;
using maya::kernels::detail::rms_elem;
using maya::kernels::detail::rms_mean;
using maya::kernels::detail::rms_scale;
}  // namespace glimmer::kernels::detail

#include <cmath>
#include <cstddef>

namespace glimmer::kernels {
namespace df2 {

// ---- the load-time widening of the BF16 conv / selector weights (the plan's load rule).  The two
// df2_widen_* entries (declared in dflash2.hpp, defined per backend - they are host-only load-time
// transforms) run these, so both backends widen to the same bits.

GL_DEVICE float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t) h << 16;
    float v;
    __builtin_memcpy(&v, &bits, 4);
    return v;
}

// ---- the grouped dynamic convolution (llama.cpp's build_dflash2_conv), one output element.
// x is the block's [rows][H]; `dyn` points at this row's side slice (row r, side s:
// dyn + r * dyn_stride + s * kernel * groups), `base` at the side's [kernel][H] slice
// (base + s * H * kernel).  out[r][c] = sum_{o < kernel, r - o >= 0} (base[o][c] + dyn[o][c / group])
// * x[r - o][c] - the shift is within the block (o past the block's front contributes zero), the
// taps accumulate in double and round once to f32.
GL_DEVICE float conv_elem(const float* x, const float* dyn, const float* base, int64_t r, int64_t c,
                          int64_t H, int64_t group, int64_t kernel) {
    const int64_t groups = H / group;
    double acc = 0.0;
    for (int64_t o = 0; o < kernel; ++o) {
        if (r - o < 0) continue;
        const float w = base[o * H + c] + dyn[o * groups + c / group];
        acc += (double) w * (double) x[(r - o) * H + c];
    }
    return (float) acc;
}

// ---- the rope table (ref.py's rope, ggml_rope_cache_init's incremental f32 theta).  One row:
// ts = powf(freq_base, -2 / rope_dim) in f32, theta starts at the position and multiplies by ts
// each pair, and each pair's cos / sin are the f64 trig of the f32 theta rounded once to f32.
// table: [2][rope_dim / 2] (cos then sin per pair).
GL_DEVICE void rope_table_row(int32_t pos, float theta, int64_t rope_dim, float* table) {
    const float ts = powf(theta, (float) (-2.0 / (double) rope_dim));
    float t = (float) pos;
    for (int64_t i = 0; i < rope_dim / 2; ++i) {
        table[i] = (float) std::cos((double) t);
        table[rope_dim / 2 + i] = (float) std::sin((double) t);
        t = (float) (t * ts);
    }
}

// The rotation, llama.cpp's LLM_ARCH_DFLASH rope type: NEOX - the pairs of head values are offset by
// rope_dim / 2 (ggml-cpu's rotate_pairs with n_offset = n_dims / 2), pair d < rope_dim / 2 rotating the
// elements d and d + rope_dim / 2 by the row's entry for pair d.  (The trunk's rope is the consecutive-
// pair NORMAL type - llama_model_rope_type lists MUSE_GLIMMER there and DFLASH under NEOX - so the two
// models' rotations differ and each follows its own.)
// The products are rounded on their own before the add (nvcc / hipcc contract a * b - c * d into an FMA
// by default; the CPU backend builds with -ffp-contract=off), so both backends land the same bits.
GL_DEVICE float rope_mul(float a, float b) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

GL_DEVICE float rope_elem(int64_t d, const float* y, const float* table, int64_t rope_dim) {
    const int64_t half = rope_dim / 2;
    const int64_t i = d < half ? d : d - half;
    const float c = table[i], s = table[half + i];
    const float v0 = y[i], v1 = y[i + half];
    return (d < half) ? rope_mul(v0, c) - rope_mul(v1, s) : rope_mul(v0, s) + rope_mul(v1, c);
}

// ---- one (row, head) RMS norm + rope (GL0.4's rms order over the head, then rope_elem).  `y` is
// the caller's head_dim scratch (the normed head the rotation reads its pair from); out gets the
// rotated head.
GL_DEVICE void norm_rope_head(const float* in, const float* gamma, float eps, const float* table,
                              float* y, float* out, int64_t head_dim) {
    double ss = 0.0;
    for (int64_t d = 0; d < head_dim; ++d) ss += (double) in[d] * (double) in[d];
    const float scale = detail::rms_scale(detail::rms_mean(ss, head_dim), eps);
    for (int64_t d = 0; d < head_dim; ++d) y[d] = detail::rms_elem(in[d], scale, gamma[d]);
    for (int64_t d = 0; d < head_dim; ++d)
        out[d] = table == nullptr ? y[d] : rope_elem(d, y, table, head_dim);
}

// ---- the attention's score (ref.py's: the f64 dot times ref.py's f32 scale, kept in double) and
// the softmax + weighted sum (ref.py's attention: max, exp, sum, normalise, then the f64 dot with
// V, rounded once to f32).  krow / vrow are one key's head; `scores` is the caller's row scratch
// (nkeys doubles).
GL_DEVICE float attn_scale(int64_t head_dim) { return (float) (1.0 / std::sqrt((double) head_dim)); }

GL_DEVICE double attn_score(const float* q, const float* k, int64_t head_dim, float scale) {
    double s = 0.0;
    for (int64_t d = 0; d < head_dim; ++d) s += (double) q[d] * (double) k[d];
    return s * (double) scale;
}

// The softmax over one query's scores, in place (ref.py's attention: max, exp, sum, normalise -
// masked keys carry -INFINITY and become 0).  The weighted sum with V follows in the backend's
// loop, in the same op order on both: per output dim d, acc = 0 in double; over the keys,
// acc += (scores[j]) * v_j[d]; out[d] = (float) acc - the probabilities in double, the row rounded
// once to f32.
GL_DEVICE void attn_softmax(double* scores, int64_t nkeys) {
    double m = -INFINITY;
    for (int64_t j = 0; j < nkeys; ++j) m = m < scores[j] ? scores[j] : m;
    double l = 0.0;
    for (int64_t j = 0; j < nkeys; ++j) {
        scores[j] = scores[j] == -INFINITY ? 0.0 : std::exp(scores[j] - m);
        l += scores[j];
    }
    for (int64_t j = 0; j < nkeys; ++j) scores[j] /= l;
}

// ---- top-k's order (QFN's df2_topk's `better`): value-descending, ties to the lower index.
GL_DEVICE bool topk_better(float va, int64_t ia, float vb, int64_t ib) {
    return va > vb || (va == vb && ia < ib);
}

// ---- the selector's codebook dot (the walk's score term): succ row against pred * gate, in
// double, rounded once to f32; the logit is added in f32 (QFN's df2_select's sc[j]).
GL_DEVICE double cb_dot(const float* a, const float* b, int64_t rank) {
    double s = 0.0;
    for (int64_t r = 0; r < rank; ++r) s += (double) a[r] * (double) b[r];
    return s;
}

GL_DEVICE float select_score(float unary, double dot) { return unary + (float) dot; }

// The walk's probability: the pick's softmax over the row's k scores (the exp sum in double,
// rounded once; QFN's out_prob = 1 / sum exp(sc - max)).
GL_DEVICE float select_prob(const float* sc, int64_t top_k, int64_t pick) {
    double z = 0.0;
    const double m = (double) sc[pick];
    for (int64_t j = 0; j < top_k; ++j) z += std::exp((double) sc[j] - m);
    return (float) (1.0 / z);
}

}  // namespace df2

// ---- the host-side halves both backends share: the scratch's plan (the class lays its state out
// the same way on every backend - state_bytes() prices this plan, so the two cannot drift) and the
// block's tokens.  Plain host C++, no GL_DEVICE (the devices never run these); portable under
// nvcc / hipcc / g++ alike.

constexpr int64_t kCtxChunk = 16;      ///< the context update's rows per chunk (the scratch prices one)
constexpr int64_t kHeadDimMax = 256;   ///< the gate's head-dim ceiling (the stack scratch)

// The scratch's layout, in floats (the int32 buffers priced separately): the context chunk's four
// buffers, then the block's, then the selector's.  Both backends price it the same way.
struct ScratchPlan {
    int64_t ctx_a, ctx_k, ctx_v, ctx_tab;
    int64_t inpL, xn, xn2, dyn, q, k, qn, kblk, v, ao, o, gate, up, act, mlp, tab, hp, topval;
};

inline ScratchPlan scratch_plan(const DFlash2Geometry& g) {
    const int64_t N = g.n_embd, I = g.n_ff, NH = g.q_heads, NKV = g.kv_heads;
    const int64_t HD = g.head_dim, B = g.block, projected = dflash2_conv_stride(g);
    ScratchPlan p;
    p.ctx_a   = kCtxChunk * N;
    p.ctx_k   = kCtxChunk * NKV * HD;
    p.ctx_v   = kCtxChunk * NKV * HD;
    p.ctx_tab = kCtxChunk * HD;
    p.inpL = B * N;
    p.xn   = B * N;
    p.xn2  = B * N;
    p.dyn  = B * projected;
    p.q    = B * NH * HD;
    p.k    = B * NKV * HD;
    p.qn   = B * NH * HD;
    p.kblk = B * NKV * HD;
    p.v    = B * NKV * HD;
    p.ao   = B * NH * HD;
    p.o    = B * N;
    p.gate = B * I;
    p.up   = B * I;
    p.act  = B * I;
    p.mlp  = B * N;
    p.tab  = B * HD;
    p.hp   = (B - 1) * g.rank;
    p.topval = (B - 1) * g.top_k;
    return p;
}

inline size_t scratch_floats(const ScratchPlan& p) {
    return (size_t) (p.ctx_a + p.ctx_k + p.ctx_v + p.ctx_tab + p.inpL + p.xn + p.xn2 + p.dyn + p.q +
                     p.k + p.qn + p.kblk + p.v + p.ao + p.o + p.gate + p.up + p.act + p.mlp + p.tab +
                     p.hp + p.topval);
}

// The block's rows' tokens: the anchor then the mask (the target's embedding, raw - df2_embed).
inline void block_tokens(const DFlash2Geometry& g, int32_t anchor, std::int32_t* toks) {
    toks[0] = anchor;
    for (int64_t r = 1; r < g.block; ++r) toks[r] = (int32_t) g.mask_token;
}

}  // namespace glimmer::kernels