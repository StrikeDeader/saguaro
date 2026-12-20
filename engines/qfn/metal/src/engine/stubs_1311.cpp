// metal/src/engine/stubs_1311.cpp - the 1.3.11 P40 (Pascal) entry points the Metal engine does not implement: the host
// code in core/native_dense.cpp and core/verify.cpp calls them, their bodies are CUDA only (fused_gr.cu, native_router.cu,
// native_mmvq.cu).  Each answers its documented "not here" so the caller takes the path it takes on any other card:
//   hc_p40_pack          null: "another card or shape" - fused_gr_read_multi reads the GGUF's blocks as before
//   hc_p40_forget        nothing to forget (no copy was ever made)
//   router_plan_p40      false: the P40 router plan did not run - the caller's ordinary routing follows
//   native_q8_0_sm60_pack_exact  false: not packed - the caller skips the matrix (its `continue`)

#include <cstddef>
#include <cstdint>

#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_router.hpp"

namespace strata::kernels {
void* hc_p40_pack(const void*, int, bool) { return nullptr; }
void hc_p40_forget(const void*) {}
bool router_plan_p40(const float*, const uint16_t*, float*, int32_t*, float*, int, const TurboRoute&, void*, const int32_t*, int,
                     const uint8_t*, const unsigned long long*, long long, int32_t*, long long, uint32_t*, unsigned*, void*, void*,
                     const uint16_t*, float*) {
    return false;
}
bool native_q8_0_sm60_pack_exact(const void*, int, int, const char*) { return false; }
void native_q8_sm60_beside(int) {}   // (1.3.13: the sm_60 Q8 launch's workgroup cap beside the indexer - a CUDA-only knob; nothing to set on Metal)
}  // namespace strata::kernels
