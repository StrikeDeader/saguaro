// The indexer tail of a QSA layer: [4][128] raw keys of the last cells (slot = cell % 4), then a window's own rows
// [8][128].  A window of more than one row holds its raw keys in those (qsa.metal, QsaArgs.hold) until the verdict; the
// commit moves the kept ones into the tail, as CUDA's restores its snapshot and appends them again: a rejected draft past
// a block's end must not take the place of a kept cell's key, which that block's pooled key still needs.
#pragma once

#include <cstdint>
#include <cstring>

namespace strata::metal_engine {
constexpr int kTailCells = 4, kTailDim = 128;
constexpr size_t tail_bytes(int max_rows) { return 4 * (size_t) (kTailCells + max_rows) * kTailDim; }
inline void tail_commit(float* tail, int64_t pos0, int n_keep) {
    for (int t = 0; t < n_keep; ++t)
        std::memcpy(tail + ((pos0 + t) % kTailCells) * kTailDim, tail + (kTailCells + t) * kTailDim, 4 * kTailDim);
}
}  // namespace strata::metal_engine
