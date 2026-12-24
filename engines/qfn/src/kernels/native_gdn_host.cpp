// src/kernels/native_gdn_host.cpp - the host half of src/kernels/cuda/native_gdn.cu (MU-11, PLAN-migration P4
// item 7): the native GDN kernel's enabled switch and its accessors, moved verbatim out of the .cu.
// Backend-neutral: CUDA, HIP and the later Metal build share this file.  The kernels and their launches stay in
// native_gdn.cu; the engine's host code reads the switch through native_gdn_enabled() as before.
#include "saguaro_qfn/kernels/native_gdn.hpp"

#include <atomic>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
}  // namespace

void native_gdn_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_gdn_enabled() { return enabled.load(std::memory_order_relaxed); }

}  // namespace strata::kernels
