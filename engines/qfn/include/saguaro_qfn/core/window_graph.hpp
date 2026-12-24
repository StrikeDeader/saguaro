#pragma once
// Which graph variant a verify window runs with, and when the decision is made (#9342, Strata PR 9342).
// Header-only so a CPU test can run it (src/core/window_graph_test.cpp).

namespace strata::core {

/// The zero-doorbell verdict from the two residency flags: the graph that plans from the device's residency
/// table alone (no doorbells, no per-layer host service) is only right while every expert of the stage is in
/// VRAM (`all_resident`, set once at init) and no loan, VRAM shrink or swap has marked the host table -1
/// (`ar_off`, refresh_ar's read of the table).  Otherwise the doorbell graph runs and the host serves every
/// layer.  Verifier::ar_on() is this.
///
/// #9342: the verdict is taken ONCE, at launch (after refresh_ar), and stored with the window; the service side
/// serves the STORED verdict for the window's whole life.  A loan landing between launch and service must not
/// flip the in-flight window to the other variant's service: the launched graph then waits for doorbell rings
/// the host now withholds (or finishes without ringing any) and the window times out at its first layer, its
/// GPU waits released (#267).
inline bool window_zero_doorbell(bool all_resident, bool ar_off) { return all_resident && !ar_off; }

}  // namespace strata::core