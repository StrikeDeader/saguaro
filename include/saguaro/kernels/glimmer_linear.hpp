// include/saguaro/kernels/glimmer_linear.hpp - the dense linear layers and norms (GL0.4), SHARED: the five
// rows DESIGN-glimmer-shared.md marks shared - the embedding read with its weightless RMS-norm, the fused
// [q, gate, k, v] projection, the norm + residual + quantise sandwich, SwiGLU and the q8_1 activation
// quantise - plus the gemv / gemv_q / rms_norm / silu_mul entries they are built on.  Q15's rule: "what
// both need goes in the shared registry, not the family" (the 27B fuses the gate into the Q projection and
// carries the same norms / SwiGLU / activation quantise), so the library moved here from
// models/glimmer/kernels/ (GL0.4 as delivered); models/glimmer links it through its own target, never the
// reverse.  The registry's variant table carries the five rows (tools/gen_kernel_registry.py); the parity
// test against the family-local version they moved from is src/kernels/glimmer_linear_parity.cpp.
//
// Everything between the projections' inputs and outputs that ref.py (tools/glimmer) transcribes from
// llama.cpp 3cf03257's muse-glimmer.cpp: the embedding read, the [q, gate, k, v] projections, the two
// post-norm + residual + pre-norm + quantise sandwiches, SwiGLU, and the GEMV / multi-row GEMM they sit
// on.  Activations are llama.cpp's q8_1 (one block per 32 values: an fp16 scale and an fp16 warp sum of
// the ORIGINAL floats, then int8 codes) - Q4 step 1, the format the bring-up parity is held to.
//
// Geometry (30B: n_embd 6656, n_ff 19968, 4096 q / 4096 gate / 256 k / 256 v rows; tiny: 128 / 256):
//
//     x (rows, n_in) --[attn_norm]--> qkv_gate --> q, gate, k, v
//     ... attention ...   o_proj --> y
//     sandwich(y, xin, post_w, pre_w) --> res_out (= ffn_inp), pre, preq
//     preq --[ffn up/gate]--> swiglu --> act --> down
//
// WEIGHT TYPES.  `type` is the stable ggml id, so no ggml runtime dependency enters the library:
// F32 0, F16 1, Q4_0 2, Q5_0 6, Q8_0 8, Q3_K 11, Q4_K 12, Q5_K 13, Q6_K 14, IQ2_XXS 16, IQ3_XXS 18,
// IQ4_NL 20, IQ3_S 21, IQ2_S 22, IQ4_XS 23, BF16 30, Q2_0 42.  Weights are row-major GGUF blocks in the
// caller's buffer, unmodified - the same blocks maya::kernels::native_mmvq reads, so a weight tensor
// needs no conversion to reach either backend.
//
// BACKENDS.  One API, one implementation per build: src/kernels/cpu/glimmer_linear.cpp (host, the backend
// every CPU test runs) or src/kernels/cuda/glimmer_linear.cu (CUDA / HIP, the one source - nvcc sm_75+
// and hipcc wave32).  Both run the same per-element body (glimmer_linear_body.inc), so an element's op
// order is the same on every backend; the reductions (the norms' sums, the q8_1 block sums) are per
// backend.  Pointer space follows the backend: host pointers for the CPU backend, device pointers for the
// CUDA / HIP one - except embd_norm, which dequantizes the embedding row on the HOST by design (the plan's
// "Q4_K row dequant on the host") on both.
//
// NUMERICS.  The CPU backend is the reference every golden is held to: a GEMV row accumulates f32
// products in double and rounds once to f32 (ref.py's mm), and a norm follows ggml-cpu's order - a double
// sum of f32 squares, an f32 mean and scale, then f32 (x * scale) * w.  The GPU backend runs the same
// body; its dot order is per thread and agrees to within an ulp or two, as nemochonk's gdp kernels do.
#pragma once

#include "saguaro/kernels/glm_mmvq.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>   // the body's gl_tanh (std::tanh in double, ::tanhf in float): the old-compiler gate
                   // (tools/old_compiler_check.py) caught the body's std::tanhf - GCC 11's libstdc++ does not
                   // declare it (GCC 12 added it) and nvcc 12.0's device pass does not either; ::tanhf is the
                   // same libm function where std::tanhf exists, and the body takes it directly
#include <limits>

// The act_i8 helpers below are called from device code (glimmer_linear.cu's dot_act_i8 and quantise kernel),
// so under nvcc / hipcc they are host + device.  __host__ / __device__ are nvcc's own language extensions
// (and the HIP runtime's), available before cuda_runtime.h - glimmer_linear_body.inc's GLM_LINEAR_DEVICE
// relies on the same - so a plain host build (glimmer_linear.cpp, the tests) sees an empty macro and these
// stay ordinary inline.
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#define GLIMMER_HD __host__ __device__
#else
#define GLIMMER_HD
#endif

namespace maya::kernels {

/// The stable ggml type ids this library accepts.  The same ids maya::kernels::native_mmvq takes, so a
/// weight tensor's type reaches either backend unchanged.
enum WeightType : int {
    kF32 = 0,
    kF16 = 1,
    kQ4_0 = 2,
    kQ5_0 = 6,
    kQ8_0 = 8,
    kQ3_K = 11,
    kQ4_K = 12,
    kQ5_K = 13,
    kQ6_K = 14,
    kIQ2_XXS = 16,
    kIQ3_XXS = 18,
    kIQ4_NL = 20,
    kIQ3_S = 21,
    kIQ2_S = 22,
    kIQ4_XS = 23,
    kBF16 = 30,
    kQ2_0 = 42,
};

// Backend choice (kernel-names-143): the entry points below are declared in
// `maya::kernels::cpu` and forwarded from here only when the translation unit
// links the CPU library alone (MAYA_KERNELS_CPU_IMPL from maya_kernels_cpu,
// with no MAYA_KERNELS_GPU_IMPL from maya_kernels or maya_kernels_metal).
// The GPU backends declare them directly in maya::kernels, so the CPU and GPU
// implementations never share a symbol name and link order cannot pick one
// silently.  The inline helpers (supported, min_n_in, weight_bytes, ...) stay
// in maya::kernels on every backend.
/// The route's one switch, SAGUARO_GLM_MMVQ, read once per process (glm_mmvq.hpp's rule: "0" keeps the
/// per-row kernel for every shape; unset or any other value routes).
/// One reader for the whole lane: the CUDA / HIP backend defines it here's counterpart in
/// src/kernels/cuda/glimmer_linear.cu (the read the env lint and tools/gen_env_switch_table.py scan -
/// they cover src/ and engines/, not this header), and the family's own kernels - the drafter's
/// projections, the head's dot - ask it instead of reading the environment again, so the route is one
/// decision in one place.  The CPU backend has no counterpart and never calls it or glm_mmvq_routes
/// below (nothing on the CPU side routes), so a CPU translation unit that did would not link.
bool glm_mmvq_on();   // declared on every backend; defined only by the GPU ones (the CPU backend never calls it)

/// Allocates what the multi-row route needs on the current card for launches on `stream` (2.5 MB where it runs mmvq_tc, else nothing), so that no
/// captured gemv_q allocates.  A call that finds nothing reserved still works.  No-op on the CPU backend.
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
namespace cpu {
#endif
void gemv_q_reserve(void* stream);
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
}  // namespace cpu
#endif

/// True when a GEMV of this shape would take the route at all: the switch on, the type one
/// native_mmvq reads, n_in a multiple of the type's block, and n_in / n_out inside native MMVQ's int
/// range.  The row count and the card do not enter - glm_mmvq.hpp's gates do not depend on them - so
/// a caller that asks this once can route every projection of the shape, and a shape the route would
/// refuse keeps today's kernel rather than changing the activation's form for nothing.  Inline and
/// pure over glm_mmvq.hpp's route(), so every build that includes this header has it.
inline bool glm_mmvq_routes(int type, std::int64_t n_in, std::int64_t n_out) {
    if (!glm_mmvq_on()) return false;
    if (n_in > (std::int64_t) std::numeric_limits<int>::max() ||
        n_out > (std::int64_t) std::numeric_limits<int>::max())
        return false;
    // one row: the gates (the switch, the type, n_in's block) are row- and card-independent, so this
    // asks exactly "would this shape route at all"
    return glm_mmvq::route(true, 0, type, 1, n_in, n_out) != glm_mmvq::kOldKernel;
}

/// True for a type gemv / gemv_q / embd_norm take.  The capability query only; the entries below throw on
/// an id this returns false for.
inline bool supported(int type) noexcept {
    switch (type) {
        case 0: case 1: case 2: case 6: case 8: case 11: case 12: case 13: case 14: case 16: case 18:
        case 20: case 21: case 22: case 23: case 30: case 42:
            return true;
        default:
            return false;
    }
}

/// The reduction axis's minimum, per type: 256 for the super-block formats (Q3_K, Q4_K, Q5_K, Q6_K,
/// IQ2_XXS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS), 64 for Q2_0, 32 otherwise.  Glimmer's real dims satisfy all
/// of them (6656 = 26 x 256, 19968 = 78 x 256, 4096, 256).
inline int64_t min_n_in(int type) noexcept {
    switch (type) {
        case 11: case 12: case 13: case 14: case 16: case 18: case 21: case 22: case 23: return 256;
        case 42: return 64;
        default: return 32;
    }
}

/// One weight tensor's bytes: n_out rows of n_in elements each, GGUF blocks unmodified.
inline std::size_t weight_bytes(int type, int64_t n_in, int64_t n_out) {
    switch (type) {
        case 0: return (std::size_t) n_in * (std::size_t) n_out * 4;
        case 1: case 30: return (std::size_t) n_in * (std::size_t) n_out * 2;
        case 2: case 20: return (std::size_t) (n_in / 32) * 18 * (std::size_t) n_out;
        case 6: return (std::size_t) (n_in / 32) * 22 * (std::size_t) n_out;
        case 8: return (std::size_t) (n_in / 32) * 34 * (std::size_t) n_out;
        case 42: return (std::size_t) (n_in / 64) * 18 * (std::size_t) n_out;
        case 11: return (std::size_t) (n_in / 256) * 110 * (std::size_t) n_out;
        case 23: return (std::size_t) (n_in / 256) * 136 * (std::size_t) n_out;
        case 16: return (std::size_t) (n_in / 256) * 66 * (std::size_t) n_out;
        case 18: return (std::size_t) (n_in / 256) * 98 * (std::size_t) n_out;
        case 21: return (std::size_t) (n_in / 256) * 110 * (std::size_t) n_out;
        case 22: return (std::size_t) (n_in / 256) * 82 * (std::size_t) n_out;
        case 12: return (std::size_t) (n_in / 256) * 144 * (std::size_t) n_out;
        case 13: return (std::size_t) (n_in / 256) * 176 * (std::size_t) n_out;
        case 14: return (std::size_t) (n_in / 256) * 210 * (std::size_t) n_out;
        default: return 0;
    }
}

// ---- q8_1 activations.  36 bytes per 32 values, no row padding: column j of a (rows, n_in) activation
// starts at (const uint8_t *) xq + j * q8_1_row_bytes(n_in).
inline std::size_t q8_1_row_bytes(std::int64_t n_in) {
    return ((std::size_t) n_in / 32) * 36;
}
inline std::size_t q8_1_bytes(int64_t n_in, std::int64_t rows) {
    return (std::size_t) rows * q8_1_row_bytes(n_in);
}

/// x (rows, n_in) -> xq, one q8_1 block per 32 values per column.  n_in must be a positive multiple of
/// 32.  The block's scale is min(amax / 127, 65504) and its sum the warp sum of the ORIGINAL floats,
///  both clamped to +/-65504 - llama.cpp's quantize_q8_1, bit for bit (the CPU backend reproduces the
/// butterfly's add order, so a block's two halves are the same bits on both backends).
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
namespace cpu {
#endif
void quantize_q8_1(const float* x, void* xq, int64_t n_in, std::int64_t rows, void* stream);

// ---- the projections.  Weights are (n_out, n_in) row-major; x is (rows, n_in); y is (rows, n_out).
/// rows = 1 is decode, 1..16 verify, more are the reads (the GPU chunks them into <=8-column launches).
/// gemv takes f32 activations; gemv_q takes the q8_1 form of the same activations.
void gemv(int type, const void* w, const float* x, float* y, std::int64_t n_in, std::int64_t n_out,
          std::int64_t rows, void* stream);
void gemv_q(int type, const void* w, const void* xq, float* y, std::int64_t n_in, std::int64_t n_out,
            std::int64_t rows, void* stream);

/// One layer's four projections in one call: q (rows, n_q), the attention output gate (rows, n_gate),
/// k and v (rows, n_k / n_v).  The activation is quantised ONCE into xq and all four read that one
//  buffer, which is the fusion's whole point - four projections, one quantisation pass.
///
///   w_q, w_gate, w_k, w_v  (n_q | n_gate | n_k | n_v, n_in) row-major, all of `type`
///   x     (rows, n_in)     f32, the layer's pre-norm input
///   xq    q8_1_bytes(n_in, rows), filled here
void qkv_gate(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
              const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v,
              std::int64_t n_in, std::int64_t n_q, std::int64_t n_gate, std::int64_t n_k,
              std::int64_t n_v, std::int64_t rows, void* stream);
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
}  // namespace cpu
#endif

// ---- SwiGLU: act = silu(gate) * up over (rows, n).  actq (optional, q8_1_bytes(n, rows)) gets the
// q8_1 form of act, which is what ffn_down reads.
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
namespace cpu {
#endif
void swiglu(const float* gate, const float* up, float* act, void* actq, std::int64_t n,
            std::int64_t rows, void* stream);

/// The block every layer closes with, fused: the post-norm of the block's output, the residual add, the
//  next block's pre-norm and its q8_1 quantisation.  This is ref.py's
//
//      pa   = rms_norm(y, null, post_eps) * post_w
//      res  = pa + xin
//      pre  = rms_norm(res, pre_w, eps)
//
// in one pass, so the residual and the pre-norm input never round-trip through memory.
///
///   y, xin (rows, n)   the block's output and its input (the tensor the residual adds to)
///   post_w (n), pre_w (n) - either null is a weightless norm: the element is (x * scale) * 1.0, the
///       CPU backend's tolerated semantics (rms_norm's w null likewise), and the GPU kernel guards the
///       same way (the review's C1: the golden-parity test passes pre_w null at l_out)
///   res_out (rows, n)  pa + xin;  pre (rows, n)  the pre-norm;  preq (optional) q8_1 of pre
void sandwich(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
              float eps, float* res_out, float* pre, void* preq, std::int64_t n, std::int64_t rows,
              void* stream);

/// ggml_rms_norm (+ the ggml_mul the weight is applied with) in ggml-cpu's order: a double sum of f32
/// squares, an f32 mean and scale, then f32 (x * scale) * w.  w null is the weightless norm (the
//  embedding read and the post-norms' first half).
void rms_norm(const float* x, const float* w, float eps, std::int64_t n, std::int64_t rows, float* y,
              void* stream);

/// silu(gate) * up elementwise, f32 in and out.  swiglu's act without the quantisation.
void silu_mul(const float* gate, const float* up, float* act, std::int64_t n, void* stream);

/// Layer 0's input: each token's embedding row dequantized on the host, then the weightless RMS-norm
//  fused into it (ref.py's embd_norm).  Host pointers on every backend - the row is dequantized here,
/// not on the card, so the token gather never touches device memory for a quantised embedding.
///
///   w      (vocab, n_embd) row-major of `type`;  tokens (n_tokens)
///   out    (n_tokens, n_embd)
void embd_norm(int type, const void* w, const std::int32_t* tokens, float eps, std::int64_t n_embd,
              std::int64_t n_tokens, float* out, void* stream);
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
}  // namespace cpu
#endif

// ---- per-token INT8 activations (GL0.10, Q4 step 2: the trained W4A8 numerics).  One scale per row
// (the token): f32, amax / 127 over the row's fabsf in index order; the codes are the row's values
// divided by that f32 scale IN DOUBLE, rounded half to even and clamped to [-128, 127] - the tree's
// int8 activation rule (engines/qfn's quantize_act, as dp4a_mmq.hpp pins it), applied per token
// instead of per 32-value block, and Meta's "dynamic per-token symmetric INT8" (PLAN-glimmer Q4:
// the rounding differs from llama.cpp's q8_1 - half to even, not half away from zero).  An all-zero
// row stores scale 0 and zero codes.  Layout: per row the n_in int8 codes, then the f32 scale -
// column j of a (rows, n_in) activation starts at (const int8_t *) xq + j * act_i8_row_bytes(n_in),
// the row's scale at (const uint8_t *) xq + (size_t) r * act_i8_row_bytes(n_in) + n_in.

/// The weight types the integer-dot entries walk (the K-quants and Q8_0 - the block walks of
/// engines/qfn's dp4a_mmq.hpp, with the per-token scale in place of the q8_1 block's).  The other
/// supported types run gemv_q_i8 / mmq_i8's dequant path (the weight dequantised, the activation
/// expanded code * scale, the products accumulated in double - gl0-4's gemv_q arithmetic on the
/// per-token form).
GLIMMER_HD inline bool act_int8_types(int type) noexcept { return type == 8 || type == 12 || type == 13 || type == 14; }

GLIMMER_HD inline std::size_t act_i8_row_bytes(std::int64_t n_in) { return (std::size_t) n_in + 4; }
GLIMMER_HD inline std::size_t act_i8_bytes(std::int64_t n_in, std::int64_t rows) {
    return (std::size_t) rows * act_i8_row_bytes(n_in);
}

/// x (rows, n_in) -> xq, one per-token INT8 quantisation per row.  n_in must be a positive multiple
/// of 32.  The CPU backend is the reference; the GPU's per-row kernel reproduces its bits (the amax
/// is exact under any add order, the codes' rule is per element).
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
namespace cpu {
#endif
void quantize_act_i8(const float* x, void* xq, int64_t n_in, std::int64_t rows, void* stream);

/// The GEMV / MMVQ variant: the quantised activation against the weights, rows 1..16 (decode,
/// verify) - the reads' tiled form is mmq_i8.  Integer types (act_int8_types) walk the blocks with
/// the exact int32 code products and the f32 per-sub-block combine (dp4a_mmq.hpp's expression and
/// order, the per-token scale in the activation's place); the other supported types run the dequant
/// path above.  A type outside the library's table throws, as gemv_q's does.
void gemv_q_i8(int type, const void* w, const void* xq, float* y, std::int64_t n_in, std::int64_t n_out,
               std::int64_t rows, void* stream);

/// The MMQ variant: the same arithmetic over more rows (the reads).  The values are gemv_q_i8's bit
/// for bit (the CPU backend walks one (row, output) at a time); the GPU launches the tiled kernel -
/// a block's weight rows read once against the token tile, the dot4 backend's sums in the same
/// order as the per-thread kernel's - and the tensor-core tiles (sm_75+ IMMA, gfx11/12 iu8 WMMA)
/// whose sums are the same value to float rounding, as glm_fast.cu's Q4_K mma kernel's note says.
void mmq_i8(int type, const void* w, const void* xq, float* y, std::int64_t n_in, std::int64_t n_out,
            std::int64_t rows, void* stream);

/// The fused [q, gate, k, v] projection on the per-token form: the activation quantised ONCE into
/// xq (act_i8_bytes(n_in, rows)) and all four reading that one buffer - qkv_gate's fusion with the
/// trained activation format.
void qkv_gate_i8(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
                 const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v,
                 std::int64_t n_in, std::int64_t n_q, std::int64_t n_gate, std::int64_t n_k,
                 std::int64_t n_v, std::int64_t rows, void* stream);

/// SwiGLU on the per-token form: act = silu(gate) * up, and actq (optional, act_i8_bytes(n, rows))
/// gets the per-token INT8 form of act - what ffn_down's gemv_q_i8 reads.
void swiglu_i8(const float* gate, const float* up, float* act, void* actq, std::int64_t n,
               std::int64_t rows, void* stream);

/// The sandwich on the per-token form: the post-norm, the residual add, the next block's pre-norm
/// and preq's per-token INT8 quantisation (optional) in one pass - sandwich's fusion with the
/// trained activation format.
void sandwich_i8(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
                 float eps, float* res_out, float* pre, void* preq, std::int64_t n, std::int64_t rows,
                 void* stream);
#if defined(MAYA_KERNELS_CPU_IMPL) && !defined(MAYA_KERNELS_GPU_IMPL)
}  // namespace cpu

inline void gemv_q_reserve(void* stream) { cpu::gemv_q_reserve(stream); }
inline void quantize_q8_1(const float* x, void* xq, int64_t n_in, std::int64_t rows, void* stream) {
    cpu::quantize_q8_1(x, xq, n_in, rows, stream);
}
inline void gemv(int type, const void* w, const float* x, float* y, std::int64_t n_in, std::int64_t n_out,
                std::int64_t rows, void* stream) {
    cpu::gemv(type, w, x, y, n_in, n_out, rows, stream);
}
inline void gemv_q(int type, const void* w, const void* xq, float* y, std::int64_t n_in, std::int64_t n_out,
                  std::int64_t rows, void* stream) {
    cpu::gemv_q(type, w, xq, y, n_in, n_out, rows, stream);
}
inline void qkv_gate(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
                    const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v,
                    std::int64_t n_in, std::int64_t n_q, std::int64_t n_gate, std::int64_t n_k,
                    std::int64_t n_v, std::int64_t rows, void* stream) {
    cpu::qkv_gate(type, wq, w_gate, wk, wv, x, xq, y_q, y_gate, y_k, y_v, n_in, n_q, n_gate, n_k, n_v, rows,
                  stream);
}
inline void swiglu(const float* gate, const float* up, float* act, void* actq, std::int64_t n,
                  std::int64_t rows, void* stream) {
    cpu::swiglu(gate, up, act, actq, n, rows, stream);
}
inline void sandwich(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
                    float eps, float* res_out, float* pre, void* preq, std::int64_t n, std::int64_t rows,
                    void* stream) {
    cpu::sandwich(y, xin, post_w, pre_w, eps_post, eps, res_out, pre, preq, n, rows, stream);
}
inline void rms_norm(const float* x, const float* w, float eps, std::int64_t n, std::int64_t rows, float* y,
                    void* stream) {
    cpu::rms_norm(x, w, eps, n, rows, y, stream);
}
inline void silu_mul(const float* gate, const float* up, float* act, std::int64_t n, void* stream) {
    cpu::silu_mul(gate, up, act, n, stream);
}
inline void embd_norm(int type, const void* w, const std::int32_t* tokens, float eps, std::int64_t n_embd,
                     std::int64_t n_tokens, float* out, void* stream) {
    cpu::embd_norm(type, w, tokens, eps, n_embd, n_tokens, out, stream);
}
inline void quantize_act_i8(const float* x, void* xq, int64_t n_in, std::int64_t rows, void* stream) {
    cpu::quantize_act_i8(x, xq, n_in, rows, stream);
}
inline void gemv_q_i8(int type, const void* w, const void* xq, float* y, std::int64_t n_in, std::int64_t n_out,
                     std::int64_t rows, void* stream) {
    cpu::gemv_q_i8(type, w, xq, y, n_in, n_out, rows, stream);
}
inline void mmq_i8(int type, const void* w, const void* xq, float* y, std::int64_t n_in, std::int64_t n_out,
                  std::int64_t rows, void* stream) {
    cpu::mmq_i8(type, w, xq, y, n_in, n_out, rows, stream);
}
inline void qkv_gate_i8(int type, const void* wq, const void* w_gate, const void* wk, const void* wv,
                       const float* x, void* xq, float* y_q, float* y_gate, float* y_k, float* y_v,
                       std::int64_t n_in, std::int64_t n_q, std::int64_t n_gate, std::int64_t n_k,
                       std::int64_t n_v, std::int64_t rows, void* stream) {
    cpu::qkv_gate_i8(type, wq, w_gate, wk, wv, x, xq, y_q, y_gate, y_k, y_v, n_in, n_q, n_gate, n_k, n_v, rows,
                     stream);
}
inline void swiglu_i8(const float* gate, const float* up, float* act, void* actq, std::int64_t n,
                     std::int64_t rows, void* stream) {
    cpu::swiglu_i8(gate, up, act, actq, n, rows, stream);
}
inline void sandwich_i8(const float* y, const float* xin, const float* post_w, const float* pre_w, float eps_post,
                       float eps, float* res_out, float* pre, void* preq, std::int64_t n, std::int64_t rows,
                       void* stream) {
    cpu::sandwich_i8(y, xin, post_w, pre_w, eps_post, eps, res_out, pre, preq, n, rows, stream);
}
#endif

// ---- the per-arch-class activation-path setting (Q4 step 2).  The default is q8_1 on every class
// until G2 decides per arch (the G2 bar is the manager's; PLAN-glimmer Q4 / GR7: per-token INT8
// becomes a class's default where its KL holds, q8_1 stays where it does not and on the arches
// without an int8 dot - sm_60 and Metal).  The registry's "act_mmq_i8" variants (quant "int8") are
// what a class moves to when its G2 holds; the engine asks for the class's act_path_for_class()
// and pick() answers - q8_1 (the portable variant) until then.  GL0.9's tuning rows will carry the
// per-class value (DESIGN-glimmer-shared.md: "per-family rows in the registry's tuning/*.toml
// class tree"); this table is the compiled default the library and its tests hold.
enum ActPath : int { kActPathQ8_1 = 0, kActPathInt8 = 1 };

/// The CFG-5 classes whose G2 has decided per-token INT8.  Empty until G2 runs.
inline constexpr const char* const kActPathInt8Classes[] = {nullptr};

/// A class's compiled default.  A null or unknown class reads q8_1 - never an abort (D-005).
inline ActPath act_path_for_class(const char* class_id) {
    if (class_id == nullptr) return kActPathQ8_1;
    for (int i = 0; kActPathInt8Classes[i] != nullptr; ++i)
        if (std::strcmp(class_id, kActPathInt8Classes[i]) == 0) return kActPathInt8;
    return kActPathQ8_1;
}

}  // namespace maya::kernels
