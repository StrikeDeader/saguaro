// src/core/image_arch_test.cpp - the image-version rule for the sm_80+ tensor-core kernels (saguaro_qfn/core/image_arch.hpp):
// a kernel gated on __CUDA_ARCH__ >= 800 runs only on an sm_80+ card with an sm_80+ image loaded; an older image
// JIT-compiled on a newer card is a trap, so the host keeps the pre-sm_80 kernel.  No GPU: the card is the
// (cc_major, ptx, binary) triple the rule is given, faking cudaDeviceGetAttribute and cudaFuncGetAttributes.
#include "saguaro_qfn/core/image_arch.hpp"

#include <cstdio>

int main() {
    using strata::image_sm80_or_newer;
    using strata::sm80_kernel_selected;
    int fails = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", what);
            ++fails;
        }
    };
    // the image rule: both the PTX and the binary must be sm_80+ (80)
    check(image_sm80_or_newer(80, 80), "sm_80 PTX + sm_80 binary: the image is sm_80+");
    check(image_sm80_or_newer(86, 86), "sm_86 PTX + sm_86 binary: the image is sm_80+");
    check(image_sm80_or_newer(89, 89), "sm_89 PTX + sm_89 binary: the image is sm_80+");
    check(image_sm80_or_newer(90, 90), "sm_90 PTX + sm_90 binary: the image is sm_80+");
    check(!image_sm80_or_newer(75, 75), "sm_75 PTX + sm_75 binary: not sm_80+");
    check(!image_sm80_or_newer(70, 70), "sm_70 PTX + sm_70 binary: not sm_80+");
    check(!image_sm80_or_newer(0, 0), "a failed query (0, 0): not sm_80+");
    check(!image_sm80_or_newer(86, 75), "an sm_86 PTX with an sm_75 binary: not sm_80+ (one leg old)");
    check(!image_sm80_or_newer(75, 86), "an sm_75 PTX with an sm_86 binary: not sm_80+ (one leg old)");
    // the full rule: an sm_80+ card AND an sm_80+ image (fake device CC x fake image version)
    check(sm80_kernel_selected(8, 86, 86), "sm_86 card, sm_86 image: the kernel runs");
    check(sm80_kernel_selected(8, 80, 80), "sm_80 card, sm_80 image: the kernel runs");
    check(sm80_kernel_selected(9, 90, 90), "sm_90 card, sm_90 image: the kernel runs");
    check(sm80_kernel_selected(12, 120, 120), "sm_120 card, sm_120 image: the kernel runs");
    check(!sm80_kernel_selected(7, 86, 86), "sm_75 card, sm_86 image: no (the card is older than sm_80)");
    check(!sm80_kernel_selected(8, 75, 75), "sm_86 card, sm_75 image: no (the loaded image is the trap) - the RTX 3070 case");
    check(!sm80_kernel_selected(8, 0, 0), "sm_86 card, no code: no");
    check(!sm80_kernel_selected(6, 75, 75), "sm_61 card, sm_75 image: no");
    check(!sm80_kernel_selected(7, 75, 75), "sm_75 card, sm_75 image: no (both legs older than sm_80)");
    if (fails == 0) std::printf("image_arch_test: ok\n");
    return fails == 0 ? 0 : 1;
}
