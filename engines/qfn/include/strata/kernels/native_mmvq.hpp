#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

// Native GGUF Q2_0, Q4_0, Q5_0, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL
// and IQ4_XS / CUDA Q8_1 adapters, pinned to llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, sm_120 generic MMVQ.
// All pointers are device pointers, at least 4-byte aligned, with no overlap.
// All calls enqueue on the explicit non-null CUDA stream; no allocation or wait.
// The translation unit must use --use_fast_math, as the pinned CUDA oracle does.
//
// Shapes use GGUF order: n_in is the contiguous reduction dimension, n_out is
// the weight row count, and ncols is the activation column/token count, 1..8
// (plan v0.3 P3). Columns are contiguous: activation column j is x + j * n_in
// (its Q8_1 blocks at j * n_in / 32) and output column j is y + j * n_out. See
// native_mmvq_set_multi_exact for how ncols > 1 relates to ncols == 1.
// n_in must be a positive multiple of 32 for quantization/Q4_0/Q5_0/Q8_0/IQ4_NL,
// 64 for Q2_0, or 256 for the other formats. n_out must be positive. Weights remain
// unmodified row-major GGUF blocks: Q3_K=110, Q4_K=144, Q5_K=176, Q6_K=210 and
// IQ4_XS=136 bytes per 256 elements; Q2_0 is 18 bytes per 64 elements.
// Q4_0/IQ4_NL=18, Q5_0=22, Q8_0=34 bytes per 32 elements.
// Q8_1 scratch has 36 bytes per 32 elements, with no extra row padding here.
// Input floats must be finite, and their block scales/sums representable in FP16.
std::size_t native_q8_1_bytes(int n_in, int ncols = 1);

// Layout for ncols > 1. false: llama.cpp's generic multi-column table (upstream), equal to ncols == 1 to
// float rounding, speed not yet measured. true (default): the ncols == 1 layout, every column bitwise equal to a
// single-column call. Set before
// graph capture; captured graphs keep the kernels they captured.
void native_mmvq_set_multi_exact(bool exact);
bool native_mmvq_multi_exact();
// B6 (lab, opt-in SAGUARO_B6_MMVQ_ROWS=1): the exact multi-column layout with the activation blocks of every column
// loaded once per weight block and reused across the block's rows (bitwise the same sums as the default exact
// layout). 0 = off (default), 1 = 2 rows per block, 2 / 4 / 8 = that many rows. Q4_K, Q5_K, Q6_K and IQ4_XS only.
// Set before graph capture.
void native_mmvq_set_b6_rows(int mode);
int native_mmvq_b6_rows();

/// This thread's next SAGUARO_Q8_SM60 launches: at most this many workgroups an SM (0: the default), so the small kernels of
/// another stream find room beside them.  The same output.
void native_q8_sm60_beside(int blocks_per_sm);

// One quantization may serve multiple weight matrices sharing the same input.
// Q8_1 stores FP16 scale and FP16 warp sum of the ORIGINAL float inputs; it does
// not reconstruct that sum from the quantized integers.
void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols,
                          void* stream);

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream);

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

// Convenience composition: caller owns scratch sized by native_q8_1_bytes.
void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream);

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

/// SAGUARO_Q8_PACKED=1 (opt-in): a lossless load-time repack of a Q8_0 matrix into a qs plane (n_out x n_in int8)
/// followed by a d plane (n_out x n_in / 32 fp16), the same bytes (34 per 32 values). A registered matrix's
/// native_q8_0_mmvq calls (keyed by its GGUF-layout device pointer, which stays valid for the prompt path) read the
/// packed copy instead; every output is bitwise equal to the GGUF-layout kernels.
bool native_q8_0_packed_enabled();
bool native_q8_0_packed_eligible(int n_in, int n_out);
void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out);
void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out);
void native_q8_0_packed_unregister(const void* gguf_weights);
/// SAGUARO_Q8_SM60 (on by default on a Pascal card, cc 6.x, since PA9; =0 off, =1 forces on any card for tests):
/// every Q8_0 dense matrix is packed as above whatever its shape, and the
/// Q8_0 decode GEMVs run a kernel written for compute capability 6.0 (q8_sm60.cuh; not bitwise the exact kernels).
/// native_q8_0_sm60_pack packs a device matrix here (the head) and owns the copy until native_q8_0_sm60_release;
/// native_q8_0_sm60_pack_quiet is the same with no line for a success (the caller sums several up).
bool native_q8_0_sm60_pack(const void* weights, int n_in, int n_out, const char* what);
bool native_q8_0_sm60_pack_quiet(const void* weights, int n_in, int n_out, const char* what);
/// As _quiet, for a matrix the GGUF-layout kernels served so far: its products keep their bits (n_in a multiple of 1024).
bool native_q8_0_sm60_pack_exact(const void* weights, int n_in, int n_out, const char* what);
/// The same for a matrix that nothing but native_mmvq reads (the MTP drafter's draft head subset): where every column
/// count takes the Pascal kernel and the planes stay 16-byte aligned, they replace the GGUF blocks in the matrix's own
/// allocation (the same byte count, staged through the host: no second copy); otherwise a packed copy as
/// native_q8_0_sm60_pack makes. Either way native_q8_0_sm60_release must run before the caller frees the matrix.
bool native_q8_0_sm60_pack_in_place(void* weights, int n_in, int n_out, const char* what);
void native_q8_0_sm60_release(const void* weights);
/// SAGUARO_Q8_SM60=1 (CUDA) / SAGUARO_Q8_ONE_COPY=1 (HIP, gfx12), one copy (Qwen4 by default on CUDA -
/// q8_one_copy_rule.hpp; =0 keeps both, =1 any model): the dense loader uploads only the packed planes of an eligible
/// Q8_0 matrix and registers them under their own pointer, which becomes the matrix's native_data. Every reader of
/// such a key takes the planes: native_q8_0_mmvq (the Pascal kernel, or where it declines a shape the exact packed
/// kernel, bitwise the GGUF-layout kernels it replaces), the prompt path's dequant_* (dequant_bf16.cu) and
/// native_mmvq_il, which declines the key and runs native_mmvq instead (#15: the interleaved Q8_0 kernel walks
/// 34-byte GGUF Q80Blocks and would read the planes' int8 bytes as fp16 block scales). CUDA: false where a reader
/// could still need the GGUF blocks (SAGUARO_B6_MMVQ_ROWS). HIP (gfx12): opt-in - SAGUARO_Q8_ONE_COPY=1 and the
/// packed kernel (SAGUARO_Q8_PACKED) on; the prompt path's quantized MMQ (SAGUARO_DENSE_MMQ) has no planes reader,
/// so native_dense.cpp keeps a matrix two-copy while that switch is on (q8_one_copy_rule.hpp's q8_one_copy_matrix_ok).
bool native_q8_0_one_copy();
void native_q8_0_planes_register(const void* planes, int n_in, int n_out);
struct Q8Planes { const int8_t* qs; const void* d; int n_in, n_out; };   // d: n_out x n_in / 32 fp16
/// the planes of a key native_q8_0_planes_register made (no GGUF blocks behind it); false for any other pointer
bool native_q8_0_planes_of(const void* key, Q8Planes& out);
/// SAGUARO_SM75_Q8G=1 (opt-in, Turing): Q8_0 calls of 2-8 columns with n_out >= SAGUARO_SM75_Q8G_MIN_OUT (2048) run a
/// warp-per-row kernel on the GGUF layout, activations staged in shared memory; bitwise the default kernel's outputs.
/// Tests and benchmarks: force -1 = the env switch, 0 off, 1 on (any CUDA card); rows a warp 0 = SAGUARO_SM75_Q8G_ROWS
/// (2); min_out -1 = SAGUARO_SM75_Q8G_MIN_OUT.
void native_q8_0_turing_tune(int force, int rows, int min_out);
bool native_q8_0_turing_takes(int n_in, int n_out, int ncols);
/// SAGUARO_SM75_Q8G_CHECK=1|2 (debug): per device, the calls checked against the default kernel and the outputs that differ.
void native_q8_0_turing_report();

/// SAGUARO_Q6_PACKED=1 (opt-in): a packed copy of a Q6_K matrix (the output heads) - the same bytes as ql / qh /
/// scales / d planes - that native_q6_k_mmvq calls on `weights` read instead (bitwise equal outputs). The copy is
/// owned here: native_q6_k_pack builds it from the device matrix (false: not eligible or failed; nothing changes),
/// native_q6_k_unpack frees it. SAGUARO_Q6P_SELFTEST=1 checks it bitwise and times it at load.
bool native_q6_k_packed_enabled();
bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what);
void native_q6_k_unpack(const void* weights);

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream);

// Storage/dispatch helpers take stable GGML type IDs, avoiding a ggml runtime
// dependency in the engine: Q4_0=2, Q5_0=6, Q8_0=8, Q3_K=11, Q4_K=12, Q5_K=13,
// Q6_K=14, IQ4_NL=20, IQ4_XS=23, Q2_0=42. Unsupported IDs throw in the byte-count
// and launch helpers; only the
// capability query returns false.
bool native_mmvq_supported(int ggml_type) noexcept;
std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out);
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream);
/// S26 SAGUARO_LFUSE: native_mmvq(w1 -> y1) and native_mmvq(w2 -> y2), same type / shape / input, in ONE launch,
/// bitwise the two calls. Returns false (nothing launched) where that is not the case (Q8_0, 2-8 columns only).
bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream);

// Fork F4 (Eddoursul): 2..4 columns also INTERLEAVED, so one 16-byte load reads a position of every column: CP = 2 (2
// columns) or 4 (3-4), zero-padded; nb = n_in / 32 blocks; int32 bm[nb][8][CP] (block-major), int32 pm[8][nb][CP]
// (position-major), float d[nb][CP] (each block's scale as the dots read it, __low2float of ds).
constexpr int native_q8_1_il_cp(int ncols) { return ncols <= 2 ? 2 : ncols <= 4 ? 4 : 8; }
std::size_t native_q8_1_il_bytes(int n_in, int ncols);
// Writes the interleaved copy of 2..4 columns of plain q8_1 blocks (native_quantize_q8_1's, or a fused producer's)
// to x_il (native_q8_1_il_bytes): the same values in the same bytes.
/// native_quantize_q8_1 and native_q8_1_interleave in one launch (CUDA): the same bytes in both buffers.
void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream);
void native_q8_1_interleave(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream);
// True when native_mmvq_il runs its own kernel for this call (IQ4_XS, Q4_K, Q5_K, Q6_K, 2-4 columns, the exact
// layout; Q8_0 too on sm_61 with SAGUARO_SM61_Q8IL=1, 2-8 columns).
bool native_mmvq_il_supported(int ggml_type, int ncols, int n_out);
// native_mmvq for 2..4 columns whose copy native_q8_1_interleave wrote, bitwise native_mmvq's output: kernels in which a
// warp takes 1, 2 or 4 rows and reads the columns from the interleaved copy; native_mmvq (x_q8_1) when not supported,
// and - #15 - when `weights` is a one-copy Q8_0 key native_mmvq_il_declines_planes recognizes.
// #15 (issue ksanislo/saguaro): the IL path's decline rule, pure - the registry query (native_q8_0_planes_of's answer
// for `weights`) rides in as `planes_key`.  Only Q8_0 is ever registered as planes, and only a one-copy key is: a
// two-copy GGUF key (SAGUARO_Q8_PACKED, or SAGUARO_Q8_ONE_COPY=0) keeps the interleaved kernel.  The interleaved
// Q8_0 kernel walks 34-byte GGUF Q80Blocks; over the planes alone it reads the int8 bytes as fp16 block scales.
// q8il_one_copy_select_test pins the rule without a GPU.
inline bool native_mmvq_il_declines_planes(int ggml_type, bool planes_key) { return ggml_type == 8 && planes_key; }
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream);
// The table's rows a warp (0, 1, 2, 4; 0 = native_mmvq's kernels) for a card of compute capability `cc` (major * 10 + minor).
// Per-architecture tables plus SAGUARO_MMVQ_IL_ROWS; see native_mmvq.cu and docs/MMVQ_IL_TABLE.md.
int native_mmvq_il_rows_for(int cc, int ggml_type, int ncols, int n_out);
// Tests and benchmarks: every native_mmvq_il call takes `rows` a warp (0: the table).
void native_mmvq_il_tune(int rows);

/// SAGUARO_SM61_Q8IL (default OFF on compute capability 6.1 for 1.3.6 - the p40-nonfinite-136 blocker made the P40's
/// logits non-finite with it on; =1 opts it in, the SAGUARO_SM61_Q8ROWS1 idiom): Q8_0 joins the interleaved multi-row
/// kernels. A verify window's 2..8 batched rows (the decoding chats + MTP draft rows) load each Q8_0 weight block once
/// and dp4a it against every interleaved column, bitwise the per-row kernel's outputs (the body is CPU-pinned by
/// q8il_rows_test, the walk and the whole call by mmvq_il_parity's Q8_0 cases on the card - every table cell is speed
/// only). Only sm_61 has a Q8_0 table, so no other card takes the kernel unless a test names rows for type 8
/// (SAGUARO_MMVQ_IL_ROWS / native_mmvq_il_tune). enabled() is the choice for this device; taken() counts the calls the
/// kernel has taken (0 proves it never ran).
bool native_mmvq_sm61_q8il_enabled();
unsigned long long native_mmvq_sm61_q8il_taken();

} // namespace strata::kernels
