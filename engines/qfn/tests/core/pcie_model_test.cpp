// S3 (b): the CPU / PCIe split model (include/saguaro_qfn/core/pcie_model.hpp) - the plan it makes from measured
// costs, on the two shapes the survey cares about: a compute-bound lane (the 9800X3D: d ~ 0, stream most
// misses) and a DRAM-bound pool (the 5090 + 9950X3D box: d ~ c, few move). Header-only, CPU.
#include "saguaro_qfn/core/pcie_model.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// Feed the fits a full grid of (n_c, n_p) at the given true costs, a few rounds (lam = 0.995 forgetting).
void feed(strata::core::PcieModel& M, double a, double c, double d, double p0, double g0, double g, int rounds) {
    for (int r = 0; r < rounds; ++r) {
        M.sample(0, 0, p0, g0);
        for (int nc = 1; nc <= 8; ++nc)
            for (int np = 0; np <= 8 - nc; ++np)
                M.sample(nc, np, a + c * nc + d * np, g0 + g * np);
    }
    M.solve();
}
}  // namespace

int main() {
    using strata::core::PcieModel;
    // not ready: the fixed share stands
    {
        PcieModel M;
        M.on = true;
        check(!M.ready(), "no samples, not ready");
        check(M.pick(8, 3) == 3, "not ready: pcie_num's share");
        check(M.summary().find("not ready") != std::string::npos, "summary says not ready");
    }
    // the compute-bound lane (the 9800X3D shape): a PCIe expert does not slow the pool (d ~ 0) and the GPU has
    // slack - the model streams most of the misses
    {
        PcieModel M;
        M.on = true;
        feed(M, 0.30, 0.069, 0.0, 0.30, 0.20, 0.05, 4);
        check(M.ready(), "grid fed, ready");
        check(M.c > 0.060 && M.c < 0.078, "the pool's per-expert cost recovered");
        check(M.d < 0.005, "a compute-bound lane: d ~ 0");
        const int m = M.pick(8, 0);
        check(m >= 5, "streams most of the misses when the lane is compute-bound and the GPU has slack");
        check(M.summary().find("the split follows the fits") != std::string::npos, "summary says the fits decide");
    }
    // the DRAM-bound pool (the 5090 + 9950X3D measurement): a PCIe copy slows the pool nearly as much as a CPU
    // expert (d ~ c), so the lane's time barely falls - and with the GPU already busy (g0 high) the max is
    // minimized with few moved
    {
        PcieModel M;
        M.on = true;
        feed(M, 0.30, 0.069, 0.069, 0.30, 0.80, 0.05, 4);
        check(M.ready(), "grid fed, ready");
        check(M.d > 0.055, "a DRAM-bound pool: d ~ c");
        const int m = M.pick(8, 0);
        check(m <= 2, "few move when the copies cost the pool what the experts cost and the GPU is busy");
    }
    // a busy GPU alone (d ~ 0 but no slack): the split stays small - streaming is only free while the GPU waits
    {
        PcieModel M;
        M.on = true;
        feed(M, 0.30, 0.069, 0.0, 0.30, 0.80, 0.05, 4);
        const int m = M.pick(8, 0);
        check(m <= 2, "a busy GPU caps the stream even with d ~ 0");
    }
    // off: never ready, the share stands, no explore
    {
        PcieModel M;
        feed(M, 0.30, 0.069, 0.0, 0.30, 0.20, 0.05, 4);
        check(!M.ready(), "off: not ready");
        check(M.pick(8, 2) == 2, "off: the share stands");
        bool moved = false;
        for (int i = 0; i < 128; ++i)
            if (M.pick(8, 0) != 0) moved = true;
        check(!moved, "off: no explore, no streaming");
    }
    // explore: every 64th layer with a miss nudges one expert across, so both fits keep seeing both sides
    {
        PcieModel M;
        M.on = true;   // not ready: the share (0) stands, and the 64th call is the one that moves
        int ones = 0;
        for (int i = 0; i < 64; ++i)
            if (M.pick(8, 0) == 1) ++ones;
        check(ones == 1, "the 64th call moves one across (explore)");
    }
    // summary_due: one line every `every` windows, and never while off
    {
        PcieModel M;
        M.on = true;
        int due = 0;
        for (int i = 0; i < 512; ++i)
            if (M.summary_due(128)) ++due;
        check(due == 4, "the summary is due every 128th window");
        PcieModel N;
        bool any = false;
        for (int i = 0; i < 512; ++i)
            if (N.summary_due(128)) any = true;
        check(!any, "off: never due");
    }
    if (failures != 0) return EXIT_FAILURE;
    std::printf("pcie_model_test: ok\n");
    return EXIT_SUCCESS;
}
