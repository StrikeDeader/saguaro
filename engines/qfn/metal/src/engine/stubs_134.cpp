// metal/src/engine/stubs_134.cpp - the 1.3.4 qe batch's CUDA / HIP kernels that shared host code calls; Metal reads their
// switches as off (verify.cpp, gdn_conv_fuse.hpp), so these are never reached: the fusion declines, the splits stop by name.

#include "saguaro_qfn/kernels/gdn_conv_fuse.hpp"
#include "saguaro_qfn/kernels/splitk.hpp"

namespace strata::metal_engine { void missing(const char* name); }

namespace strata::kernels {
bool gdn_qkv_conv_silu(const uint8_t*, const uint8_t*, const SForm&, const uint8_t*, const float*, const float*, float*,
                       int64_t, int64_t, float*, const float*, int64_t, void*) {
    return false;   // (declined: the unfused sequence runs)
}
void bf16_gemv_fp32_mmvf_splitk(const float*, int64_t, const uint16_t*, float*, int64_t, int64_t, int64_t, int, int, float*,
                                void*) {
    strata::metal_engine::missing("strata::kernels::bf16_gemv_fp32_mmvf_splitk");
}
void gdn_ab_splitk(const float*, const uint16_t*, const uint16_t*, const float*, const float*, float*, float*, int, int, int,
                   int, float*, void*) {
    strata::metal_engine::missing("strata::kernels::gdn_ab_splitk");
}
void gdn_ab_splitk_q8(const float*, const void*, const void*, const float*, const float*, float*, float*, int, int, int, int,
                      float*, void*) {
    strata::metal_engine::missing("strata::kernels::gdn_ab_splitk_q8");
}
}  // namespace strata::kernels
