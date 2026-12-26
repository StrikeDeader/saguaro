// models/nemochonk/kernels/scratch_moves.hpp - how often a kernel scratch buffer has moved: a recorded step holds
// the addresses of the time it was recorded, so its key takes this count (NcModel::step_places)
#pragma once
#include <atomic>
#include <cstdint>

namespace nemochonk::kernels {
inline std::atomic<uint64_t>& scratch_moves() {
    static std::atomic<uint64_t> n{0};
    return n;
}
}  // namespace nemochonk::kernels
