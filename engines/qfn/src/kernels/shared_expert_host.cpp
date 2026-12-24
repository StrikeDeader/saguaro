// src/kernels/shared_expert_host.cpp - the host half of src/kernels/cuda/shared_expert.cu (MU-11, PLAN-migration
// P4 item 7): the native BF16 path switch and the scratch sizing, moved verbatim out of the .cu.  Backend-neutral:
// CUDA, HIP and the later Metal build share this file.  The kernels, the launch wrappers and their dispatch stay
// in shared_expert.cu; their reads of the switch go through shared_expert_native_bf16_enabled() as before.
#include "saguaro_qfn/kernels/shared_expert.hpp"

#include <cstdint>

namespace strata::kernels {
namespace {
bool native_bf16 = false;
}  // namespace

void shared_expert_set_native_bf16(bool enabled) { native_bf16 = enabled; }
bool shared_expert_native_bf16_enabled() { return native_bf16; }

uint64_t shared_expert_scratch_bytes(int64_t n_ff) {
    // gate (n_ff f32) | up (n_ff f32) | q8_0 (n_ff/32*34) | q8k (n_ff/256*292) | g (1 f32), 16-byte aligned
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    return a * 2 + q0 + qk + 32;
}

}  // namespace strata::kernels
