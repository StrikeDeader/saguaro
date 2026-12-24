// include/saguaro_qfn/core/nonfinite.hpp - #879: the host half of the non-finite output guard, pure.
//
// A verify window's head logits are checked on the device beside the greedy pick: the kernel
// (strata::kernels::logits_nonfinite_rows, CUDA and HIP) writes one word per 1/16th of a row -
// flags[t * blocks + b] = 1 when slice b of row t holds a NaN or an infinity, else 0 - every word written on
// every launch, so the array needs no clearing between windows.  The words are read after the sync the window
// already does (no extra wait), by Verifier::note_nonfinite (verify.cpp), which turns them into the row mask,
// the first flagged row and that row's position: a window that met them ends its request (`DONE ... nonfinite`,
// a batch slot's `BDONE ... nonfinite`) with none of its tokens emitted, and the next request reads its prompt
// from token 0.  SAGUARO_NAN_GUARD=0 turns the check off; SAGUARO_NAN_INJECT injects a window for testing.
// This header is the reading alone - no CUDA, no device: nonfinite_scan_test pins it on the CPU.
#pragma once

#include <cstdint>

namespace strata::core {

/// The row mask of `rows` rows of `blocks` flag words each: bit t set when row t holds a non-finite logit.
/// `flags` is the kernel's mapped-host array (volatile where the GPU writes it); rows past 32 are not masked.
inline uint32_t nonfinite_rows_mask(const volatile uint32_t* flags, int rows, int blocks) {
    uint32_t mask = 0;
    for (int t = 0; t < rows && t < 32; ++t)
        for (int b = 0; b < blocks; ++b)
            if (flags[t * blocks + b] != 0) { mask |= 1u << t; break; }
    return mask;
}

/// The first flagged row of `mask`, else -1.
inline int nonfinite_first_row(uint32_t mask) {
    for (int t = 0; t < 32; ++t)
        if ((mask >> t) & 1u) return t;
    return -1;
}

/// The position of flagged row `row`: `pos_b` - the window's own per-row positions (a batch window's rows are
/// several conversations') when given, else `base + row` (one request's rows are consecutive from its first).
inline int64_t nonfinite_row_pos(int row, const int64_t* pos_b, int64_t base) {
    return pos_b != nullptr ? pos_b[row] : base + row;
}

}  // namespace strata::core