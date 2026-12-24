// saguaro_qfn/kernels/q8_one_copy_rule.hpp - which Q8_0 dense matrices may take the one copy (the packed planes alone,
// native_dense.cpp), and which reader keeps a matrix on both copies.  Host-only and dependency-free:
// src/core/q8_one_copy_rule_test.cpp.
//
// Qwen4-35B-A3B only by default: on a P40 the one copy kept Qwen4's 190 matrices bitwise, but changed
// Qwen3.8-Flash-Next's output (its 300 matrices: logits off row 0 by up to 26.9, top-1 wrong) - until pk1b finds the
// reader that still expects the GGUF layout, Flash-Next keeps both copies.  SAGUARO_Q8_ONE_COPY=1 asks for it on any
// model (pk1b's hunt, tests); =0 turns it off everywhere (native_q8_0_one_copy).
//
// gfx12 / RDNA4 (HIP): the prompt path's quantized MMQ (SAGUARO_DENSE_MMQ, compiled HIP-only) multiplies on the GGUF
// blocks directly and has no packed-planes reader, so a matrix it could reach must keep both copies.  CUDA never
// compiles that path, so the guard is inert there.  q8_one_copy_matrix_ok is the one place the per-matrix decision
// is written; native_dense.cpp uploads with it and the test pins it.
#pragma once

namespace strata::kernels {

inline bool q8_one_copy_model_ok(bool qwen4, const char* env) {
    if (env != nullptr && env[0] == '1') return true;
    return qwen4;
}

// The prompt path's quantized MMQ (SAGUARO_DENSE_MMQ) reads the GGUF blocks with no packed-planes reader.  It is
// compiled HIP-only (SAGUARO_PREFILL_MMQ && __HIPCC__), so `hip` says whether this build is the HIP backend and
// `dense_mmq` is the SAGUARO_DENSE_MMQ value.  A matrix may take the one copy where that path is not compiled or not
// switched on; it must stay two-copy on a HIP build with SAGUARO_DENSE_MMQ=1.  (Conservative: a HIP build without
// SAGUARO_PREFILL_MMQ never calls the path either, so the guard only ever forgoes the one copy, never risks it.)
inline bool q8_one_copy_prompt_safe(bool hip, const char* dense_mmq) {
    if (!hip) return true;
    return !(dense_mmq != nullptr && dense_mmq[0] == '1');
}

// The per-matrix one-copy decision native_dense.cpp uploads with.  A dense Q8_0 matrix takes the one copy (the packed
// planes as its only copy) only when every reader of it has a planes/packed path: it is packable (Q8_0, not the PLE
// key, not a merged parent's row-view source, the packed kernel on, the shape eligible), one-copy mode is on
// (native_q8_0_one_copy), it is not a merged parent whose views read its GGUF rows at an offset, the model gate
// passes, and no reader needs its GGUF blocks (the prompt-MMQ guard).  With `hip` false this is exactly the condition
// before the gfx12 work (the prompt guard is always true on CUDA).
inline bool q8_one_copy_matrix_ok(bool packable, bool one_copy_mode, bool not_merged_parent, bool qwen4,
                                  const char* one_copy_env, bool hip, const char* dense_mmq) {
    return packable && one_copy_mode && not_merged_parent && q8_one_copy_model_ok(qwen4, one_copy_env) &&
           q8_one_copy_prompt_safe(hip, dense_mmq);
}

}  // namespace strata::kernels