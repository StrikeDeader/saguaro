// include/saguaro_qfn/core/route_window.hpp - the verify window's routing branch's gate: Strata #3476's
// STRATA_ROUTE_WIN, ported as SAGUARO_ROUTE_WIN (the window router itself - moe_route_window, layer.cpp - is
// bitwise the per-token calls; route_window_parity checks that on a card).
//
// The window router: a router the native one does not take (any (n_expert, k) but the compiled shape's - a
// pruned Coder's fewer experts, say) gets the whole verify window in ONE multi-column BF16 projection and ONE
// n-token top-k instead of a projection + top-k launch pair per token.  Every row's arithmetic is the
// single-token call's (the projection is the same kernel per column, the top-k kernel per row), so
// speculative decoding's exactness does not depend on the window's shape - the tokens are the per-token
// router's, bitwise.
//
// SAGUARO_ROUTE_WIN: a gfx906 build (SAGUARO_HIP_GFX906) keeps the pre-port default - the branch was compiled
// in and taken there (b18278ce7e), and =0 is the one way to turn it off; every other backend is opt-in (=1).
// Upstream measured +9% decode on a gfx1201 R9700 (PR #3476, Coder IQ1_M, --spec 4) and Strata's
// strata-qwen4 README +11% on an RX 9070 XT / +8% on an RX 7900 XT, Qwen4-35B-A3B, identical output; we have
// not repeated those on our stack, so the default moves only after the card A/B (house rule).
// SAGUARO_ROUTE_PER_TOKEN (read in moe_route_window) forces the per-token calls whatever this switch says.
#pragma once

#include <cstdlib>

namespace strata::core {

/// The switch's answer from the environment value and the build: a gfx906 build keeps the pre-port default (on
/// unless the value starts with '0'), every other backend is off unless the value starts with '1'.  `v` is
/// getenv's answer (nullptr when unset).  Pure: route_window_test pins every case.
inline bool route_window_resolve(const char* v, bool gfx906_build) {
    if (gfx906_build) return v == nullptr || v[0] != '0';
    return v != nullptr && v[0] == '1';
}

/// The read-once answer for this build (verify.cpp's routing branch and generate.cpp's startup line read it;
/// the environment is read at the first call, as the engine's other read-once switches).
inline bool route_window_on() {
    static const bool on = route_window_resolve(std::getenv("SAGUARO_ROUTE_WIN"),
#if defined(SAGUARO_HIP_GFX906)
                                                true
#else
                                                false
#endif
    );
    return on;
}

/// The batched path's own gate (moe_route_window, layer.cpp): the native BF16 projections on (the projection
/// kernel's contract), the native router NOT taking this (n_expert, k) - a native-shaped model routes through
/// the native multi-row launch instead - SAGUARO_ROUTE_PER_TOKEN unset, and more than one row to route (a
/// one-row window takes the per-token call; one row is what the per-token loop already does).
inline bool route_window_batched(bool native_bf16, bool native_router_fits, bool route_per_token, int n) {
    return native_bf16 && !native_router_fits && !route_per_token && n > 1;
}

/// Why the verify window's routing does or does not take moe_route_window's batched path.  generate.cpp's
/// startup line prints this run's answer and route_window_test pins every case, so what the line says and
/// what the window runs cannot drift.  The order mirrors verify.cpp's branch order: the switch; then the
/// decode batch (SAGUARO_DEC_BATCH=0 turns off both batched window branches - the rows route per token);
/// then the native router taking the model's (n_expert, k) (verify.cpp's native multi-row branch runs
/// instead, and it does not need the projections flag); then route_window_batched's own conditions.
/// `native_router_fits` is the runtime predicate - native_router_enabled() && native_router_geo_fits on the
/// MODEL's geometry (a pruned variant differs from the compiled shape) - not the compiled shape's.
enum class route_window_status {
    kSwitchOff,        ///< SAGUARO_ROUTE_WIN off (the line stays silent)
    kDecBatchOff,      ///< SAGUARO_DEC_BATCH=0: verify.cpp's batched branches never run
    kNativeRouterFits, ///< the native router takes (n_expert, k): its multi-row routing runs instead
    kNoNativeBf16,     ///< the native BF16 projections off: moe_route_window's gate sends the rows per token
    kPerToken,         ///< SAGUARO_ROUTE_PER_TOKEN set: the per-token calls
    kOneRow,           ///< a one-row window: the per-token call
    kActive,           ///< the batched path: one BF16 projection + one top-k for the whole window
};

inline route_window_status route_window_status_of(bool win_on, bool dec_batch, bool native_bf16,
                                                  bool native_router_fits, bool route_per_token, int n) {
    if (!win_on) return route_window_status::kSwitchOff;
    if (!dec_batch) return route_window_status::kDecBatchOff;
    if (native_router_fits) return route_window_status::kNativeRouterFits;
    if (!native_bf16) return route_window_status::kNoNativeBf16;
    if (route_per_token) return route_window_status::kPerToken;
    if (n <= 1) return route_window_status::kOneRow;
    return route_window_status::kActive;
}

}  // namespace strata::core
