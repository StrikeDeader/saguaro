// metal/src/engine/stubs_139.cpp - the 1.3.9 kernel entry points the Metal engine does not implement (verify.cpp's
// hits-in-combine path, CUDA only).  native_moe_combine_hits_supported answers "not supported", so verify.cpp keeps
// its moe_hit_add + combine path and never calls native_moe_combine_multi_hits_added; that one stops the engine with
// its name (like stubs.cpp) should a future caller reach it.

#include "saguaro_qfn/kernels/native_moe.hpp"

namespace strata::metal_engine {
void missing(const char* name);
}

namespace strata::kernels {
bool native_moe_combine_hits_supported(const float*, const float*, const float*, int64_t, int64_t, int) { return false; }
void native_moe_combine_multi_hits_added(const float*, const float*, const int32_t*, const int32_t*, const float*,
                                         const float*, float*, int64_t, int64_t, int, void*) {
    strata::metal_engine::missing("strata::kernels::native_moe_combine_multi_hits_added");
}
}
