// src/core/pcie_fast_link_test.cpp - the PcieAuto fast-link rule (saguaro_qfn/core/pcie_fast_link.hpp), the port of
// Strata PR #8859's STRATA_PCIE_FAST_LINK: with SAGUARO_PCIE_FAST_LINK=1 on a discrete card whose measured
// link is fast (>= 20 GB/s, and at least 0.75 of the CPU pool's rate when PcieAuto refines), pcie_frac jumps
// to 1.0 - the GPU reads every miss over the link, the CPU pool is never woken; a slow link, an integrated
// card or an unset switch keep today's rule byte for byte.  No GPU: the card is the (link, pool rate,
// ceiling) figures the rule is given, as image_arch_test gives it the (cc, ptx, binary) triple.
#include "saguaro_qfn/core/pcie_fast_link.hpp"

#include <cmath>
#include <cstdio>

int main() {
    using namespace strata::core;
    int fails = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", what);
            ++fails;
        }
    };
    auto close = [](double a, double b) { return std::fabs(a - b) < 1e-9; };
    constexpr double kCeiling = 0.60;   // PcieAuto's ceiling (src/program/generate.cpp's PcieAuto::window)
    // the opt-in gate: unset, empty, 0 and an integrated card stay off; =1 on a discrete card is on
    check(!pcie_fast_link_on(true, nullptr), "unset: off");
    check(!pcie_fast_link_on(true, ""), "empty: off");
    check(!pcie_fast_link_on(true, "0"), "0: off");
    check(pcie_fast_link_on(true, "1"), "1 on a discrete card: on");
    check(!pcie_fast_link_on(false, "1"), "an integrated card: off even at =1 (Strata: APUs unchanged)");
    // the start-up share: the rule on a fast link starts at 1.0; the rule off, or a slow link, keeps
    // pcie_frac_for_gbps' rule (the base from 20 GB/s up, proportional below)
    check(close(pcie_start_frac_fast(28.9, 0.55, true), 1.0), "28.9 GB/s, rule on: 1.0");
    check(close(pcie_start_frac_fast(28.9, 0.55, false), 0.55), "28.9 GB/s, rule off: the base");
    check(close(pcie_start_frac_fast(3.2, 0.55, true), 0.55 * (3.2 / 20.0)), "3.2 GB/s, rule on: proportional");
    check(close(pcie_start_frac_fast(20.0, 0.55, true), 1.0), "20.0 GB/s (the gate itself), rule on: 1.0");
    check(close(pcie_start_frac_fast(0.0, 0.55, true), 0.55), "no probe: the base");
    // the refined share: a fast link carrying 0.75 of the pool's rate jumps past the ceiling to 1.0 ...
    check(close(pcie_share_for_fast(28.9, 34.0, kCeiling, true), 1.0), "28.9 vs 34.0 GB/s (>= 0.75): 1.0");
    check(close(pcie_share_for_fast(28.9, 38.5, kCeiling, true), 1.0), "28.9 vs 38.5 (exactly 0.75): 1.0");
    check(close(pcie_share_for_fast(28.9, 0.0, kCeiling, true), 1.0), "no pool rate yet: 1.0");
    // ... a pool faster than 0.75 of the link, a slow link or the rule off keep the balance formula
    check(close(pcie_share_for_fast(28.9, 60.0, kCeiling, true), 0.20), "28.9 vs 60.0: the balance formula");
    check(close(pcie_share_for_fast(3.2, 34.0, kCeiling, true), 0.10), "3.2 GB/s, rule on: the balance formula");
    check(close(pcie_share_for_fast(28.9, 34.0, kCeiling, false), 0.30), "28.9 vs 34.0, rule off: the balance formula");
    // the balance formula's own figures (the inline formula PcieAuto::window carried): link / (link +
    // 1.85 * rate), rounded to 0.05 within [0.10, ceiling] - a PCIe 3.0 x16 link (15.75) and a fast link
    // whose pool out-runs it both land on it, and the jump is past any ceiling (Strata's was 0.95)
    check(close(pcie_share_for_fast(15.75, 34.0, kCeiling, true), 0.20), "a PCIe 3.0 x16 link (15.75): the formula");
    check(close(pcie_share_for_fast(28.9, 34.0, 0.95, true), 1.0), "the jump is past any ceiling");
    if (fails == 0) std::printf("pcie_fast_link_test: ok\n");
    return fails == 0 ? 0 : 1;
}
