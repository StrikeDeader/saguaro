// src/ik2/ik2_wgmma.hpp - the Hopper prefill attention's keep-or-off decision (fa_wgmma, src/ik2/ik2_kernels.cu)
// as a pure function, no GPU: tests/ik2_wgmma_test.cpp.
//
// The wgmma kernel's body is Hopper's arch-specific feature (wgmma.mma_async, behind the __CUDA_ARCH_FEAT_SM90_ALL
// guards): an image without it carries a trap, and no host API tells an sm_90 image from sm_90a - the version
// fields report the same number for both (sm80-paths-audit's REPORT, §3.4's WG row and §7 item 4) - so the
// build's own device code is probed at run time instead (fa_wgmma_probe_kernel, the w4a4_probe_kernel pattern of
// engines/qfn's mmq_nvfp4_w4a4.cu): one launch reports whether the image the driver loaded was built for sm_90a.
// The probe runs only where the wgmma path could run (the switch on, the card Hopper); everywhere else - and
// wherever the probe cannot run - the mma.sync kernel is the fallback, the same answers without the warpgroup.
#pragma once

namespace ik2wgmma {

/// The wgmma prefill path runs: SAGUARO_IK2_WGMMA is not 0 (env_off), the card is Hopper (compute capability
/// major 9), and the image the driver loaded was built for sm_90a (the probe ran - probe_ran - and wrote 1).
inline bool selected(bool env_off, int cc_major, bool probe_ran, int probe_value) {
    return !env_off && cc_major == 9 && probe_ran && probe_value == 1;
}

}  // namespace ik2wgmma