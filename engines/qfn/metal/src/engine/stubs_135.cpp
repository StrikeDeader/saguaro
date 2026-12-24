// metal/src/engine/stubs_135.cpp - 1.3.5's CUDA / HIP kernel that shared host code calls: layer.cpp's elastic K/V window
// shrink (SAGUARO_KV_RESIDENT_ELASTIC, K/V streaming on a VMM card) - never reached on Metal, where K/V streaming stops first.

#include "saguaro_qfn/kernels/kv_stream.hpp"

namespace strata::metal_engine { void missing(const char* name); }

namespace strata::kernels {
void kv_stream_release(const KvStreamMap&, int64_t, int64_t, void*) {
    strata::metal_engine::missing("strata::kernels::kv_stream_release");
}
}  // namespace strata::kernels
