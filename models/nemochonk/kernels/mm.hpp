// models/nemochonk/kernels/mm.hpp - the dense matmul family (N0.9): BF16 / Q8_0 / F32 and the K-quants
// (Q4_K / Q5_K / Q6_K, the UD-Q4_K_XL file's dense tensors) GEMV-GEMM with llama.cpp's activation
// rounding, the squared-ReLU dense FFN, and the FP32 head logits.
//
// The shapes follow ref.py (tools/nemochonk, transcribed from llama.cpp 3ea58b12's mul_mat and
// build_ffn) and the QFN precedents the plan names (engines/qfn/src/prefill/gemm.cu's BF16 widening,
// its Q8 paths; the dp4a / MMQ tables stay card-side tuning, N0.11).  The K-quants take ggml's
// arithmetic instead of the QFN paths' - the Q8_K activations and the generic eight-lane vec_dot
// rows moe.hpp's kquant_row_dot transcribes - because the plan's test pins bit-exactness against
// ggml-cpu's own rows (within the fused-site bound moe_ggml_test states, where that library's
// -march=native build fuses a mul into an add on FMA machines), which the Q8_1-based QFN paths are not
// (their EXACTNESS: note).  One API, one
// implementation per build: mm_cpu.cpp (host, the parity tests' backend) or mm.cu's kernels with
// mm_launch.cu's launches (CUDA / HIP, the dsa / mqa split).  Both run the same per-element body
// (mm_body.inc), so a dot's op order is the same on every backend.  Pointer space follows the
// backend: host pointers for mm_cpu.cpp, device pointers for mm.cu (the API copies nothing itself).
// Every call takes a rows dimension (SCHED-1's shared step): rows == 1 is the decode GEMV, rows > 1
// the prefill GEMM.
#pragma once

#include <cstddef>
#include <cstdint>

namespace nemochonk::kernels {

/// A weight's storage.  W is (out_dim, in_dim), one row per output, `in` contiguous per row (the
/// GGUF order: the GGUF shape's first dim is `in`):
///   F32   in * 4 bytes
///   BF16  in * 2 bytes (ggml BF16: the high 16 bits of an f32)
///   Q8_0  in / 32 * 34 bytes (ggml Q8_0 blocks: an f16 scale + 32 int8, scale first)
///   Q4_K  in / 256 * 144 bytes (ggml Q4_K blocks: f16 d, f16 dmin, the 8 + 8 6-bit scales / mins
///          packed in 12 bytes at offset 4, then 128 4-bit codes)
///   Q5_K  in / 256 * 176 bytes (the Q4_K block plus 16 bytes of a fifth code bit at offset 16)
///   Q6_K  in / 256 * 210 bytes (ggml Q6_K blocks: 128 + 64 bytes of 6-bit codes in two halves,
///          16 int8 sub-block scales at 192, f16 d at 208)
enum class MmWeight { F32, BF16, Q8_0, Q4_K, Q5_K, Q6_K };

/// The activation rounding a matmul applies to its input, decided by the weight's type (ref.py's
/// round_act): F32 weights take the f32 activations as they are, BF16 weights round them to BF16,
/// Q8_0 weights quantise them to Q8_0 blocks the ggml-cpu SIMD way (id = 127/amax, ties to
/// even - the NC BAR's gguf.q8_0_act), and the K-quants per 256 values ggml's way
/// (quantize_row_q8_K_ref: iscale = -127/first-largest |x|, d = 1/iscale - the MoE library's
/// act_quant rule).
enum class MmAct { None, BF16, Q8_0, Q8_K };

inline MmAct mm_act_of(MmWeight w) {
    switch (w) {
    case MmWeight::F32: return MmAct::None;
    case MmWeight::BF16: return MmAct::BF16;
    case MmWeight::Q8_0: return MmAct::Q8_0;
    case MmWeight::Q4_K:
    case MmWeight::Q5_K:
    case MmWeight::Q6_K: return MmAct::Q8_K;
    }
    return MmAct::None;
}

/// One W row's bytes (`in` elements).
size_t mm_row_bytes(MmWeight w, size_t in);

/// y = round(x, act), rows * in floats.  Q8_0 requires in % 32 == 0 and Q8_K in % 256 == 0 (a
/// no-op is returned otherwise, the caller's contract); BF16 and None have no such requirement.
/// The roundings are idempotent where the family relies on it (None / BF16 / Q8_0 - the Q8_0 f16
/// scale makes the re-quantised amax exact, so a caller that pre-rounds, a fused read, and a
/// matmul that rounds again agree); Q8_K's f32 scale leaves its idempotence unpinned and nothing
/// pre-rounds with it (the K-quant matmul quantises its input internally).
void mm_round_act(const float* x, float* y, size_t rows, size_t in, MmAct act, void* stream);

/// y (rows, out_dim) = x (rows, in_dim) @ W^T: the activations rounded per mm_act_of(w), the weight
/// dequantised exactly as stored, the dot accumulated in double and rounded to f32 once (ref.py's
/// mm); the K-quants take the exact-int path instead - the activations quantised per 256 values by
/// ggml's quantize_row_q8_K_ref, the dot ggml-cpu's generic eight-lane vec_dot row (the MoE
/// library's kquant_row_dot, bit-exact with it, and with ggml-cpu's own up to the fused-site bound
/// moe_ggml_test states).  Q8_0 weights require
/// in_dim % 32 == 0 and the K-quants in_dim % 256 == 0 (a no-op is returned otherwise).
///
/// The head is this call with F32 output: the runtime's LogitsWindow (ARCH 3.1) owns the buffer and
/// N1 wires it up - N0 has no runtime dependency, so the logits land in the caller's f32 array.
void mm(const void* W, MmWeight w, const float* x, float* y, size_t rows, size_t out_dim, size_t in_dim,
        void* stream);

/// One weight of a grouped GEMV: y (rows, out_dim; rows ldy floats apart) = x @ W^T.
struct MmSeg {
    const void* W = nullptr;
    float* y = nullptr;
    size_t out_dim = 0, ldy = 0;
};
constexpr int kMmSegMax = 8;
/// Up to kMmSegMax Q8_0 weights over one input (a decode step's q / k / v / gate ... projections): the activations
/// quantised once, one launch for all of them.  false: not taken (another backend, too many rows or weights) - the
/// caller runs mm per weight.
bool mm_q8_multi(const MmSeg* segs, int n, const float* x, size_t rows, size_t in_dim, void* stream);

/// Squared ReLU with the tanh clamp, in place (ref.py's relu2_clamp: build_relu_clamp + ggml_sqr):
/// x = tanh(x / limit) * limit, then relu, then x * x.  The family pins limit = 16
/// (squared_relu_tanh_clamp_scale; geometry.from_params rejects any other value).
void ffn_relu2_clamp(float* x, size_t n, float limit, void* stream);

/// The dense FFN (the 4 dense blocks): y = Wdown @ relu2_clamp(Wup @ x), Wup (H, E), Wdown (E, H),
/// raw rows per each weight's type.  scratch is rows * H floats, caller-owned (device memory under
/// the GPU backends); limit is the pinned 16.
void ffn_dense(const void* Wup, MmWeight wup, const void* Wdown, MmWeight wdown, const float* x,
               float* scratch, float* y, size_t rows, size_t E, size_t H, void* stream);

/// The matmuls' activation scratch on the current card (the GPU backends; grow-only, per host thread): the bytes
/// for products of n = rows x in elements, and that much allocated now (a captured step must not allocate).
size_t mm_scratch_bytes(size_t n);
bool mm_scratch_reserve(size_t n);

}  // namespace nemochonk::kernels
