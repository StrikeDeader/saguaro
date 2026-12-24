// saguaro_qfn/core/image_arch.hpp - which GPU code image the driver loaded for a kernel, and whether it was built for
// the architecture that kernel's device code needs.  Host-only and dependency-free: src/core/image_arch_test.cpp.
//
// Several kernels gate their real body on __CUDA_ARCH__ >= 800 (the TF32 / INT8 / bf16 MMA tensor-core scorers:
// qsa_block_scores_tc's block_scores_tc_kernel, qsa_prompt_attn_batch's prompt_attn_i8v3_kernel, gr_upmix's
// gr_upmix_cuda_kernel) and compile to a trap or nothing below it.  The host picks one of them from the DEVICE's
// compute capability, but the kernel only runs if the image loaded was BUILT for sm_80+: a build whose newest code
// is older JIT-compiles its PTX on an sm_80+ card, and the copy of the kernel in that PTX is the trap.  The RTX 3070
// / sm_86 Windows build's "unspecified launch failure" before the first token was exactly this - an sm_75-only image
// on an sm_86 card.  cudaFuncAttributes' ptxVersion / binaryVersion (major * 10 + minor, driver_types.h) say which
// image the device runs, so the host requires them >= sm_80 before launching, and keeps the pre-sm_80 kernel otherwise.
#pragma once

namespace strata {

/// the cudaFuncAttributes ptx/binaryVersion (major * 10 + minor) an __CUDA_ARCH__ >= 800-gated kernel's image must
/// reach to run on this card: 80 = sm_80
constexpr int kSm80Image = 80;

/// the image the driver loaded for a function was built for sm_80 or newer: both a PTX and a binary the device can
/// run are sm_80+.  A failed cudaFuncGetAttributes leaves the versions at 0, which is below the bar.
inline bool image_sm80_or_newer(int ptx_version, int binary_version) {
    return ptx_version >= kSm80Image && binary_version >= kSm80Image;
}

/// an sm_80+ tensor-core kernel runs on this card and image: the device is sm_80+ AND the loaded image was built for
/// sm_80+.  The device term is the card's (or SAGUARO_EMULATE_CC's / SAGUARO_QSA_WARP's) compute capability major.
inline bool sm80_kernel_selected(int cc_major, int ptx_version, int binary_version) {
    return cc_major >= 8 && image_sm80_or_newer(ptx_version, binary_version);
}

}  // namespace strata
