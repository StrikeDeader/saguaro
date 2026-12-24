// src/kernels/ple_host.cpp - the host half of src/kernels/cuda/ple.cu (MU-11, PLAN-migration P4 item 7): the two
// native-path switches and their accessors and the block's scratch sizing, moved verbatim out of the .cu.
// Backend-neutral: CUDA, HIP and the later Metal build share this file.  The kernels, the launch wrappers and
// their dispatch stay in ple.cu; their reads of the switches go through the accessors below as before.
#include "saguaro_qfn/kernels/ngram.hpp"   // NG_HC_DIM, NG_N_EMBD, NG_HC
#include "saguaro_qfn/kernels/ple.hpp"

#include <cstdint>

namespace strata::kernels {
namespace {
bool native_bf16 = false;
bool native_postops = false;
}  // namespace

void ple_set_native_bf16(bool enabled) { native_bf16 = enabled; }
bool ple_native_bf16_enabled() { return native_bf16; }
void ple_set_native_postops(bool enabled) { native_postops = enabled; }
bool ple_native_postops_enabled() { return native_postops; }

uint64_t ple_block_scratch_bytes() {
    // five hc_dim floats + n_embd + hc, then the Q8 activation image, then the BF16 embedding copy, each
    // 16-byte aligned because `d_scratch` is cast to `float*` and `d_act` to `uint8_t*` at those offsets.
    const size_t f = (size_t) (5 * NG_HC_DIM + NG_N_EMBD + NG_HC) * sizeof(float);
    const size_t q = (size_t) (NG_N_EMBD / 32) * 34;
    const size_t e = (size_t) NG_N_EMBD * sizeof(uint16_t);
    return ((f + 15) & ~(size_t) 15) + ((q + 15) & ~(size_t) 15) + e + 256;
}

}  // namespace strata::kernels
