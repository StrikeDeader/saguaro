// models/nemochonk/moe/moe_tune.hpp - N0.11's gfx1201 tuning pass: the MoE layer's launch shape.  The
// kernels stride over blockDim.x, so the thread count is the block's; the item split runs one expert's
// work list through isplit blocks over contiguous slices of it (disjoint items, disjoint slot writes -
// the same arithmetic per item; prefill's hot experts spread).  One choice per process, resolved at load
// (CFG-2: no env knobs): the card batch walks the table, times each shape and leaves the winner selected.
#pragma once

namespace nemochonk::moe {

struct MoeShape {
    int threads;   ///< the kernels' block (the launch bounds admit up to 256)
    int isplit;    ///< the experts' item split (1: one block an expert's whole list, the default)
};
inline constexpr MoeShape kMoeShapes[] = {
    {256, 1},   // 0: N0.7's launches - the library's default
    {128, 1},   // 1: four waves a block
    {256, 4},   // 2: the experts' items over four blocks each (prefill's load balance)
};
inline constexpr int kMoeNSHapes = 3;
inline int& moe_shape_slot() {
    static int s = 0;
    return s;
}
inline void moe_set_shape(int i) {
    moe_shape_slot() = (i >= 0 && i < kMoeNSHapes) ? i : 0;
}
inline const MoeShape& moe_shape() {
    return kMoeShapes[moe_shape_slot()];
}

}  // namespace nemochonk::moe
