// include/saguaro_qfn/kernels/gdn_conv_fuse.hpp - SAGUARO_GDN_CONV_FUSE: the GDN qkv in-projection + causal
// conv + SiLU in ONE kernel (idea 6 of the QEngine survey, SURVEY.md), host-callable.
//
// Opt-in, as `fuse_decode.hpp` is: unset or 0 keeps the unfused kernels.  The fusion applies to the
// LEGACY decode path only - the native/BF16 projections and the `fused_pre` / `native_gdn` paths already
// fuse conv+SiLU(+norms) into one launch and keep their kernels, and the batch/verify path has its own
// conv (`verify_kernels.cu`) and its own fusion (`SAGUARO_FUSE_CONVAB`).  What it removes, per GDN layer
// per step: the conv kernel, its DtoD copy into `b.h` and the SiLU pass - the qkv GEMV's epilogue runs
// them instead, BITWISE what the unfused sequence produced (`fusions_parity`, `gdn_conv_fuse_test`).
// The engine prints one `saguaro gdn-conv-fuse:` line when it took effect.
#pragma once

#include "saguaro_qfn/kernels/s_gemv.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {

inline bool gdn_conv_fuse() {
    static const bool on = [] {
        const char* e = std::getenv("SAGUARO_GDN_CONV_FUSE");
#ifdef SAGUARO_GPU_METAL   // (the fused kernel is CUDA / HIP only: off on a Mac)
        if (e != nullptr && e[0] == '1')
            std::fprintf(stderr, "NOTE saguaro: SAGUARO_GDN_CONV_FUSE is CUDA / HIP only - off on Metal\n");
        return false;
#endif
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

/// `out[o] = silu(conv_step(w_qkv_row_o . x))`, one launch: the qkv row accumulated by the same warp-
/// collective row function its standalone GEMV uses (`saguaro_qfn/kernels/s_rowdev.cuh`), then the causal
/// conv step and the SiLU (`saguaro_qfn/kernels/gdn_conv_dev.cuh`) in lane 0's epilogue.
///
///   conv_state (n_out, d_conv-1) channel-major, OLDEST first, updated in place - the slide is part of
///                  the contract and `fusions_parity` compares it bitwise across steps
///   conv_w     (n_out, d_conv)   GGML-native: `conv_w[o*d_conv + i]` is tap i of channel o
///   x_q8_0 / x_q8k               the two canonical activation images; which one is read is the form's
///                  `act_kind` (S2 and Q8_0 forms read `x_q8_0`, Q8_K forms read `x_q8k`), exactly as
///                  `gemv_quantized` picks
///
/// `threads_per_row` is NOT a parameter: the S4/S8 row function is warp-collective at 32 and the S2 tree
/// is reproduced at 32, which is the engine's TPR everywhere (the note on `s_gemv_pair_silu` says the
/// same for the pair kernel).
///
/// Returns false - the caller keeps its unfused sequence - when the form or the shapes are outside the
/// warp-per-row kernel's contract (a non-power-of-two group, a group under 16, an `n_in` that is not a
/// multiple of the activation block, `d_conv < 2`, a missing image); a launch failure is fatal, as every
/// launcher here treats it.
bool gdn_qkv_conv_silu(const uint8_t* x_q8_0, const uint8_t* x_q8k, const SForm& form, const uint8_t* codes,
                       const float* scales, const float* offset, float* out, int64_t n_in, int64_t n_out,
                       float* conv_state, const float* conv_w, int64_t d_conv, void* stream);

}  // namespace strata::kernels