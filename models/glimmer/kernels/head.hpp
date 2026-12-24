// models/glimmer/kernels/head.hpp - Muse Glimmer 1.5 30B's output head (GL0.5).
//
// The head is ref.py's (tools/glimmer) last steps, transcribed from llama.cpp 3cf03257's
// muse-glimmer.cpp: the final hidden state (rows, n_embd) against the untied head output.weight
// (vocab, n_embd) - 6656 x 202,048 at 30B, Q4_K as published - and the epilogue the committed
// goldens pin (logits_head -> logits_scaled -> result_output):
//
//     scaled = raw * logit_scale                          f32
//     capped = softcap > 0 ? tanh(scaled * inv_cap) * softcap : scaled
//
// inv_cap is the cap's f32 reciprocal (head_inv_cap: 1 / softcap when the cap is on, 0 when it is
// off - the code multiplies by it rather than dividing by the cap), and the tanh runs in the body's
// accumulator (GL_ACC - double by default), rounding once to f32 (ref.py's head chain; llama.cpp's
// gemma3-style softcap: scale(logit_scale) -> scale(1/cap) -> tanh -> scale(cap)).
//
// THE EPILOGUE IS PARAMETERS, NOT CONSTANTS (DESIGN-glimmer-shared.md's head row - the entry is
// shared, not Glimmer-only): Glimmer 30B runs logit_scale 0.19612 with softcap 20; Qwen3.8-27B
// runs its own scale with the softcap OFF (softcap <= 0).  A family passes what its GGUF stores
// (muse-glimmer.logit_scale / muse-glimmer.final_logit_softcapping; a cap-less model passes 0).
//
// INTO THE RUNTIME'S LogitsWindow (ARCH 3.1, saguaro::sample::LogitsWindow): `win` is the
// window's `rows` pointer and a call writes cell 0 of each row - row r's shard lands at
// win + (r * width) * vocab + vocab_off, `vocab_len` floats (LogitsWindow::cell_at(r, 0) +
// vocab_off).  The library stays free of a runtime dependency (GL0's rule); the layout is the
// window's, and the tests build a real LogitsWindow over what the head writes.
//
// VOCAB TP SPLIT: `w` is this member's head rows - the full output.weight when the call covers
// the whole vocab, otherwise the member's shard, whose first row is global row `vocab_off`; the
// entry reads rows [0, vocab_len) of w.  The epilogue is element-wise, so a shard's logits are
// the unsplit head's logits on those rows and the members' shards concatenate to the unsplit
// result bitwise (the test holds this for 2-way and 4-way splits).
//
// BACKENDS and NUMERICS are glimmer_linear.hpp's: one API over the CPU backend (head_cpu.cpp, the
// reference) and the CUDA / HIP single source (head.cu), both running the same body
// (glimmer_linear_body.inc - the GEMV dot and the epilogue included).  A head row accumulates f32
// products in the body's accumulator (GL_ACC - double by default) and rounds once to f32 (ref.py's
// mm), then the epilogue above.  The backends' agreement is to the goldens' 1e-5 bar, not to the
// bit - the compilers' FMA contraction and the host / device tanh can differ in the last bit - and
// the on-card parity check against the goldens is what decides.  Weight
// types, q8_1 activations and the rows dimension (1 decode, 1..16 verify, more are the reads)
// are the linear layers'.
#pragma once

#include "saguaro/kernels/glimmer_linear.hpp"

namespace glimmer::kernels {

// The five shared linear rows live in maya::kernels since gl0-4-shared; the public names the head's
// backends and tests call unqualified are brought into the family's namespace here, so the head's
// code stays as the job wrote it.
using maya::kernels::gemv_q;
using maya::kernels::min_n_in;
using maya::kernels::q8_1_bytes;
using maya::kernels::q8_1_row_bytes;
using maya::kernels::quantize_q8_1;
using maya::kernels::supported;
using maya::kernels::weight_bytes;

/// The softcap's reciprocal, as ref.py computes it: 1 / softcap in f32 when the cap is on, 0
/// when it is off (softcap <= 0).  head_epilogue takes it as an argument; the backends compute
/// it once per call, so host and device agree on the bits.
inline float head_inv_cap(float softcap) { return softcap > 0.0f ? 1.0f / softcap : 0.0f; }

/// The head over f32 activations.  `x` is (rows, n_in); see the file note for the window layout,
/// the shard and the epilogue.  Throws on an unsupported type, an n_in below the type's minimum
/// or not a multiple of 32, or a shard outside the vocab; rows <= 0 is a no-op.
void head(int type, const void* w, const float* x, float* win, int64_t n_in, int64_t vocab,
          int64_t rows, int64_t width, int64_t vocab_off, int64_t vocab_len, float logit_scale,
          float softcap, void* stream);

/// The head over q8_1 activations (`xq` the q8_1 form of x, q8_1_bytes(n_in, rows)); the same
/// contract, the dot reading the quantised form (gemv_q's).
void head_q(int type, const void* w, const void* xq, float* win, int64_t n_in, int64_t vocab,
            int64_t rows, int64_t width, int64_t vocab_off, int64_t vocab_len, float logit_scale,
            float softcap, void* stream);

}  // namespace glimmer::kernels
