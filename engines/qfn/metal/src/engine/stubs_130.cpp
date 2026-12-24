// metal/src/engine/stubs_130.cpp - entry points the 1.3.0 path-B quant commits call from shared host code that Metal does not implement.
// The x86 'x' CPU rows answer "not supported" (native_expert.cpp then takes its plain rows); the rest stop the engine with their name.

#include "saguaro_qfn/kernels/dequant_bf16.hpp"
#include "saguaro_qfn/kernels/verify_kernels.hpp"
#include "saguaro_qfn/kernels/cpu/iq_avx1.hpp"
#include "saguaro_qfn/kernels/cpu/iq_avx2.hpp"

namespace strata::metal_engine { void missing(const char* name); }

namespace strata::kernels {
void dequant_bf16(int, const void*, int64_t, int64_t, int64_t, uint16_t*, void*) { strata::metal_engine::missing("strata::kernels::dequant_bf16"); }
void gdn_ab_multi_q8(const float*, const void*, const void*, const float*, const float*, float*, float*, int, int, int, void*) {
    strata::metal_engine::missing("strata::kernels::gdn_ab_multi_q8");
}
}  // namespace strata::kernels

namespace strata::kernels::cpu {
bool iq128x_supported(int) noexcept { return false; }
bool iq256x_supported(int) noexcept { return false; }
void iq128x_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) { strata::metal_engine::missing("strata::kernels::cpu::iq128x_rows"); }
void iq256x_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) { strata::metal_engine::missing("strata::kernels::cpu::iq256x_rows"); }
}  // namespace strata::kernels::cpu
