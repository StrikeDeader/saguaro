// src/kernels/native_rope_host.cpp - the host half of src/kernels/cuda/native_rope.cu (MU-11, PLAN-migration P4
// item 7): the native rope's enabled switch and the SAGUARO_ROPE_TABLE table switch, moved verbatim out of the .cu.
// Backend-neutral: CUDA, HIP and the later Metal build share this file.  The kernels and their launches stay in
// native_rope.cu, and so do rope_table_set/release/for and the mrope table state beside them (they read the
// current device through cudaGetDevice).
#include "saguaro_qfn/kernels/mrope.hpp"       // rope_table_enabled
#include "saguaro_qfn/kernels/native_rope.hpp" // native_rope_set_enabled / native_rope_enabled
#include "saguaro_qfn/kernels/rope.hpp"        // rope_table_force

#include <atomic>
#include <cstdlib>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
// opt-in: SAGUARO_ROPE_TABLE=1 (the table's angles differ from the fast-math ones in the last bits, so outputs move)
bool g_rope_table_forced = false;
}  // namespace

// exported (mrope.hpp): layer.cpp's qsa_rope_table_skipped reads it - SAGUARO_ROPE_TABLE_LAZY leaves the session's
// table out exactly when this is off and the native rope and indexer kernels compute their angles
bool rope_table_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("SAGUARO_ROPE_TABLE");
        return e != nullptr && e[0] == '1';
    }();
    return on || g_rope_table_forced;
}
void rope_table_force(bool on) { g_rope_table_forced = on; }

void native_rope_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_rope_enabled() { return enabled.load(std::memory_order_relaxed); }

}  // namespace strata::kernels
