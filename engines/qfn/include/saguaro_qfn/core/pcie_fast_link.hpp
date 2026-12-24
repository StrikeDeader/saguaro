// saguaro_qfn/core/pcie_fast_link.hpp - PcieAuto's fast-link rule: on a discrete card whose measured host->device
// link is fast, let the GPU read every missed expert over the link (pcie_frac 1.0, zero CPU-pool wakeups)
// instead of stopping at the share ceiling and paying the CPU pool's per-layer dispatch/barrier stall for the
// 1-2 missed experts the ceiling leaves over.  Port of Strata PR #8859's STRATA_PCIE_FAST_LINK (opt-in,
// default off until the card A/B); host-only and dependency-free: src/core/pcie_fast_link_test.cpp.
//
// Where the win comes from (Strata's measurement, RTX 5080 16 GB, 28.9 GB/s H2D, Qwen4-35B-A3B's partial-VRAM
// packs): a pcie_frac below 1.0 wakes the CPU expert pool for every layer that misses 1-2 experts, and the
// pool's per-round dispatch/barrier stall (1.82 ms on IQ3_S, 6.47 ms on UD-Q4_K_XL) costs more than reading
// those experts over a fast link.  pcie_frac 1.0 removes the wakeups: +36..47 % on IQ3_S, +18..57 % on
// UD-Q4_K_XL.  A slow link (a PCIe 3.0 x16 slot measures ~15.75 GB/s, a chipset x4 ~3.2) is the opposite -
// the GPU-side read is the bottleneck there - so the rule gates on the MEASURED link, never on the card's
// name, and an integrated GPU (its "host" memory is its own) stays unchanged.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace strata::core {

/// The measured H2D figure (GB/s) a link must reach for the fast-link rule: a PCIe 4.0 / 5.0 x16 link
/// (~26-28 GB/s measured); a PCIe 3.0 x16 (~15.75) and every slower link stays below it.
inline constexpr double kPcieFastLinkMinGbps = 20.0;

/// The link must also carry at least this fraction of the CPU pool's measured expert rate (GB/s): a pool
/// fast enough that the GPU-side read would stall it keeps the split, fast link or not.
inline constexpr double kPcieFastLinkRatio = 0.75;

/// The balance share's pool factor - the figure PcieAuto::kPoolFactor (src/program/generate.cpp) carries,
/// which now takes it from here (the one source).
inline constexpr double kPciePoolFactor = 1.85;

/// The opt-in gate: SAGUARO_PCIE_FAST_LINK set nonzero AND a discrete card.  (Strata's gate also carries a
/// v026 defaults-profile term; this tree has no such profile, so it drops out.)
inline bool pcie_fast_link_on(bool discrete, const char* env) {
    return discrete && env != nullptr && env[0] != 0 && std::atoi(env) != 0;
}

/// The start-up share for a probed link: the measured default from 20 GB/s up, below it in proportion to
/// the bandwidth (pcie_frac_for_gbps' rule, src/program/generate.cpp).  The fast-link rule on a fast link:
/// 1.0 - the start PcieAuto would refine from, zero CPU wakeups.
inline double pcie_start_frac_fast(double gbps, double base, bool fast_link) {
    if (fast_link && gbps >= kPcieFastLinkMinGbps) return 1.0;
    return gbps <= 0.0 ? base : base * std::min(1.0, gbps / 20.0);
}

/// PcieAuto's refined share: the balance figure link / (link + factor * pool rate), rounded to 0.05 within
/// [0.10, ceiling] - the formula PcieAuto::window carried inline.  The fast-link rule on a link at or above
/// kPcieFastLinkMinGbps that also carries kPcieFastLinkRatio of the pool's rate: 1.0, past the ceiling.
inline double pcie_share_for_fast(double link, double r, double ceiling, bool fast_link) {
    if (fast_link && link >= kPcieFastLinkMinGbps && (r <= 0.0 || link >= kPcieFastLinkRatio * r))
        return 1.0;
    return std::min(ceiling, std::max(0.10, std::round(link / (link + kPciePoolFactor * r) * 20.0) / 20.0));
}

}  // namespace strata::core
