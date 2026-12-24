// include/saguaro_qfn/prefill/tap_split.hpp - which stage of a layer split captures which DFlash2 / DMTP tap row (PLAN-bl36).
//
// A tap is data one layer produces: DFlash2's tap is layer l's completed output (mean of the hc streams), DMTP's (tap_mix)
// is layer L's attention mix - produced by layer L + 1 - and for the last layer the final mixer's output.  On one card the
// single stage captures every tap; on a layer split each stage captures the taps whose producing layer it owns
// ([stage_lb_, stage_le_)) and the last stage gathers them into the drafter's buffer (the on_taps / dm.draft target).
// Pure functions of the inputs - no CUDA - so a CPU test pins the mapping (which stage owns which tap, the final mixer
// on the last stage) without a card.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::prefill {

/// One tap of `tap_layers_`: its slot (the index in tap_layers_, the order on_taps / the drafter reads) and the layer
/// that produces its row (the stage owning that layer captures it).
struct TapRow {
    int slot = -1;      ///< the tap's index in tap_layers_
    int layer = -1;     ///< the producing layer: l for DFlash2's tap of l, L + 1 for DMTP's tap of L, n_layers - 1 for the final mixer
};

/// The taps of `tap_layers_` a stage owning [lb, le) captures, in tap_layers_ order.  `mix`: the DMTP mapping (a tap of
/// layer L is layer L + 1's attention mix; the last layer's tap is the final mixer, on the last stage); false: DFlash2's
/// (a tap of layer l is layer l's own completed output).  A tap whose producing layer is outside [lb, le) is not owned;
/// an out-of-range layer number is never owned (it captures nothing anywhere).
inline std::vector<TapRow> tap_rows_for_stage(const std::vector<int>& tap_layers, int64_t n_layers, int64_t lb,
                                              int64_t le, bool mix) {
    std::vector<TapRow> out;
    for (size_t i = 0; i < tap_layers.size(); ++i) {
        const int64_t L = tap_layers[i];
        const int64_t prod = !mix ? L : (L == n_layers - 1 ? n_layers - 1 : L + 1);
        if (L >= 0 && L < n_layers && prod >= lb && prod < le) out.push_back(TapRow{(int) i, (int) prod});
    }
    return out;
}

/// The capture slot of a tap row within the stage's own buffer: the row's index in the stage's owned list (the order
/// the stage's capture kernels write and its gather copies read).
inline int tap_local_slot(const std::vector<TapRow>& owned, int slot) {
    for (size_t i = 0; i < owned.size(); ++i)
        if (owned[i].slot == slot) return (int) i;
    return -1;
}

}  // namespace strata::prefill