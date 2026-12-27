// runtime/experts/include/saguaro/experts/pcie_model.hpp - the CPU / PCIe split model (SAGUARO_PCIE_BALANCE), as pure logic so a
// CPU test can pin the plan it makes (the batch_rows.hpp pattern).  Moved out of expert_source.hpp by S3 (b);
// the engine includes it through that header.
//
// **THE SURVEY'S QUESTION (ref/SURVEY-single-card-20261203.md (b)).** PCIe 5.0 x16 streams at ~55 GB/s while
// the 9800X3D's lane burns all 8 physical cores on the experts that are not in VRAM - does streaming more of
// them, overlapped with the GPU's own work, beat the CPU?  The model answers it per layer from measured
// times; `summary()` says what it fitted, so the mortar log can be READ (the plan's "check the plan's inputs
// on this card"): a compute-bound lane shows `d ~ 0` and the model streams most misses; the 5090 + 9950X3D
// box measured DRAM-bound (`d ~ c`) and streams few.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace saguaro::experts {

/// Verifier::set_pcie_balance: a verify window's costs, fitted to each layer's measured times (ms, least squares with
/// forgetting): the CPU pool's time with n_c CPU and n_p PCIe experts, a + c n_c + d n_p (none: p0) - d is the PCIe
/// copies' DRAM reads slowing the pool, as the pool and the link read the same RAM - and the GPU's, g0 + g n_p.  A
/// layer then reads over PCIe the m of its nmiss misses that minimizes max(GPU, CPU). Measured: an RTX 5090 + 9950X3D
/// pool is DRAM-bound (moving experts to PCIe left the pool's time where it was, d ~ c: few move), one worker on
/// ggml-cpu's dot is not (d ~ 0: most move). Until both fits have data, and while `on` is off, pcie_num's share.
struct PcieModel {
    bool on = false;
    double a = 0, c = 0, d = 0, p0 = 0, g0 = 0, g = 0;   ///< the fits (read by `pick`)
    int np0 = 0;
    double A[3][3] = {}, B[3] = {};   ///< the CPU fit's normal equations, [1, n_c, n_p]
    double C[2][2] = {}, D[2] = {};   ///< the GPU fit's, [1, n_p]
    int ncpu = 0, ngpu = 0, ngpu_p = 0;   ///< samples in each (ngpu_p: with a PCIe expert)
    uint32_t explore = 0;
    static void mean(double& v, int& n, double x) {   // the first 16 evenly, then 1/20 each
        if (n < 16) v += (x - v) / ++n;
        else v += 0.05 * (x - v);
    }
    /// One layer's times: the pool's `p` with `n_c` CPU and `n_p` PCIe experts, the GPU's `gpu` (ms).
    void sample(int n_c, int n_p, double p, double gpu) {
        constexpr double lam = 0.995;   // ~200 layers' memory: a few windows
        if (n_c == 0) mean(p0, np0, p);
        else {
            const double x[3] = {1.0, (double) n_c, (double) n_p};
            for (int i = 0; i < 3; ++i) {
                B[i] = lam * B[i] + x[i] * p;
                for (int j = 0; j < 3; ++j) A[i][j] = lam * A[i][j] + x[i] * x[j];
            }
            ++ncpu;
        }
        const double y[2] = {1.0, (double) n_p};
        for (int i = 0; i < 2; ++i) {
            D[i] = lam * D[i] + y[i] * gpu;
            for (int j = 0; j < 2; ++j) C[i][j] = lam * C[i][j] + y[i] * y[j];
        }
        ++ngpu;
        ngpu_p += n_p > 0;
    }
    /// Solve both fits (after a window). A ridge keeps a fit whose counts barely vary near its mean ratio.
    void solve() {
        if (ncpu >= 8) {
            double M[3][4];
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) M[i][j] = A[i][j] + (i == j && i > 0 ? 1e-3 * A[0][0] : 0.0);
                M[i][3] = B[i];
            }
            bool ok = true;
            for (int k = 0; k < 3 && ok; ++k) {   // Gauss-Jordan, partial pivot
                int piv = k;
                for (int i = k + 1; i < 3; ++i) if (std::abs(M[i][k]) > std::abs(M[piv][k])) piv = i;
                if (std::abs(M[piv][k]) < 1e-12) { ok = false; break; }
                for (int j = k; j < 4; ++j) std::swap(M[k][j], M[piv][j]);
                for (int i = 0; i < 3; ++i) {
                    if (i == k) continue;
                    const double f = M[i][k] / M[k][k];
                    for (int j = k; j < 4; ++j) M[i][j] -= f * M[k][j];
                }
            }
            if (ok) {
                a = std::max(M[0][3] / M[0][0], 0.0);
                c = std::max(M[1][3] / M[1][1], 0.0);
                d = std::clamp(M[2][3] / M[2][2], 0.0, c);   // a PCIe expert slows the pool at most as one of its own
            }
        }
        if (ngpu >= 8 && ngpu_p >= 4) {
            const double det = C[0][0] * C[1][1] - C[0][1] * C[1][0];
            if (std::abs(det) > 1e-12) {
                g0 = std::max((D[0] * C[1][1] - C[0][1] * D[1]) / det, 0.0);
                g = std::max((C[0][0] * D[1] - C[1][0] * D[0]) / det, 0.0);
            }
        }
    }
    bool ready() const { return on && ncpu >= 8 && ngpu_p >= 4; }
    /// The PCIe count for a layer of `nmiss` misses (`fixed`: pcie_num's).  Every 64th layer with a miss that would
    /// keep them all on one side moves one to the other, so both fits keep seeing both.
    int pick(int nmiss, int fixed) {
        int m = fixed;
        if (ready()) {
            double best = 1e300;
            for (int k = 0; k <= nmiss; ++k) {
                const double cpu = nmiss - k > 0 ? a + c * (nmiss - k) + d * k : p0;
                const double t = std::max(g0 + g * k, cpu);
                if (t < best - 1e-6) { best = t; m = k; }
            }
        }
        if (on && nmiss >= 1 && (++explore & 63u) == 0) m = m == 0 ? 1 : m == nmiss ? nmiss - 1 : m;
        return m;
    }

    /// S3 (b): the fitted costs and the fit's state, for the INFO line (Verifier::pcie_balance_window) and the
    /// bench's stats - "check the plan's inputs on this card" reads this line off the server log.
    std::string summary() const {
        char b[256];
        std::snprintf(b, sizeof b,
                      "pool %.0f us + %.0f a CPU expert + %.0f a PCIe one (DRAM contention), GPU %.0f us + %.0f a "
                      "PCIe expert; samples cpu %d gpu %d (with PCIe %d); %s",
                      1000 * a, 1000 * c, 1000 * d, 1000 * g0, 1000 * g, ncpu, ngpu, ngpu_p,
                      ready() ? "the split follows the fits" : "not ready yet - pcie_num's share");
        return b;
    }
    /// Every `every`-th window (the call counter rides the model, one per drive): time to say the summary.
    bool summary_due(int every = 128) { return on && ++summary_windows_ % every == 0; }

  private:
    int summary_windows_ = 0;
};

}  // namespace saguaro::experts
