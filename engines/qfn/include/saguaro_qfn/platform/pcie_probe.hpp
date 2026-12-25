// include/saguaro_qfn/platform/pcie_probe.hpp - the map's M2 (platform/): the PCIe/pool probes + PcieAuto + the
// warm-thread globals that lived in generate.cpp's anonymous namespace (P4 split's step 2, PLAN-p4-qfn-host-api;
// the map's R25 - pcie_auto_split_ok / pcie_fast_link_enabled / decode_defaults_arch_ok / mtp_first_default_on /
// pcie_auto_fork_arch_ok / g_last_h2d_gbps + probe_pcie_h2d_gbps / pcie_frac_for_gbps / measure_pool_affinity /
// g_warm_thr + WarmJoin).
//
// Moved from engines/qfn/src/program/generate.cpp; generate.cpp includes this and calls through - the re-export
// block stands where the region stood, so every call site is verbatim.  Not CPU-only: the probe times real
// host->device copies and the fast-link / arch readers ask the card, so the seat is strata_core's - the GPU-gated
// archive that already compiles src/platform/numa.cpp and the like, its PUBLIC GPU runtime link carrying the
// SAGUARO_USE_HIP the `#if defined(SAGUARO_USE_HIP)` lines keep verbatim (the definition rides the runtime target,
// as strata_core's graph.cpp host translation unit relies on) - and the Metal build compiles the .cpp under
// metal_compat like the host sources above it (metal/CMakeLists.txt's host list).
//
// The moved items were free functions / globals in generate.cpp's anonymous namespace; here they are external names
// of strata::platform, so the five that were `static` lose the keyword for the external linkage these declarations
// carry (REPORT lists every rewritten line - only those five).  The bodies are the moved ones, verbatim.  PcieAuto
// (its comment and all) rides the header - generate.cpp constructs and refines it in the serve loop, and window()
// reaches pcie_fast_link_enabled()'s declaration here and its definition in the .cpp.  WarmJoin / g_warm_join stay
// in the .cpp: generate.cpp names neither, and the join runs at exit exactly as it did.
#pragma once

#include <cmath>      // std::fabs (PcieAuto::window)
#include <cstdint>    // int64_t (PcieAuto's counters)
#include <string>     // std::string (probe_pcie_h2d_gbps's samples out-param)
#include <thread>     // std::thread (g_warm_thr)

#include "saguaro_qfn/core/pcie_fast_link.hpp"   // strata::core::kPciePoolFactor (PcieAuto::kPoolFactor's one source)
#include "saguaro_qfn/kernels/cpu/pool.hpp"      // strata::kernels::cpu::PoolAffinity (measure_pool_affinity's return)

namespace strata::core { class ExpertSource; }   // measure_pool_affinity times the pool over a pack's experts (pointer only here)

namespace strata::platform {

// 0.1.43 (HIP, opt-in SAGUARO_PCIE_AUTO_SPLIT=1): PcieAuto also refines a layer split's shares, each stage by its own probed link
bool pcie_auto_split_ok();

// Strata PR #8859's port (opt-in SAGUARO_PCIE_FAST_LINK=1): the fast-link rule (saguaro_qfn/core/pcie_fast_link.hpp) - a
// discrete card on a fast measured link jumps pcie_frac to 1.0; PcieAuto::window refines through it too
bool pcie_fast_link_enabled();

// 0.1.43: the HIP defaults of the decode speed push apply on gfx1200 / gfx1201 only; CUDA: always true
bool decode_defaults_arch_ok();

// 0.1.44: the pipelined decode puts the drafter on the first stage's card by default where it was measured (gfx12; the HIP builds only)
bool mtp_first_default_on();

// HIP outside gfx12: the same refinement, opt-in with SAGUARO_PCIE_FRAC_DEFAULT=auto (#2224)
bool pcie_auto_fork_arch_ok();

// The effective host->device bandwidth of the PCIe link: copies from pinned host memory, as the expert arena's reads
// are.  Four timed 256 MiB bursts, the fastest is the link's figure (#485); < 0 when the probe cannot run.
double probe_pcie_h2d_gbps(std::string* samples = nullptr);

// The last probe's reading, for the prompt planner (#2824)
extern double g_last_h2d_gbps;

// The PCIe share of the missed experts for a link measured at `gbps`: `base` from 20 GB/s up, below that in proportion
double pcie_frac_for_gbps(double gbps, double base);

// --pool-affinity measure: `all` against `p-cores` on a hybrid CPU, timed on this pack's own experts
strata::kernels::cpu::PoolAffinity measure_pool_affinity(strata::core::ExpertSource* src, int workers,
                                                         bool host_works, int tasks);

// HIP: the thread that warms hipBLAS's libraries while the expert arena loads (see warm_gemm_libraries); joined at exit
extern std::thread g_warm_thr;

// 0.1.42, CUDA single-GPU serve, no --pcie-frac: the share refined from what the CPU pool measures in the first decode
// windows.  The balance share of the missed experts is link / (link + CPU rate).  The link is the start-up probe; the CPU
// rate is the expert bytes over the pool's wall time per missed expert (ExpertDispatch::ms_run / multi_misses), which the
// engine already times.  The best shares measured with the route tail skip on (RTX 3060 0.15-0.20, Tesla P100 0.20, RTX
// A4000 flat from 0.15 to 0.40; the 0.1.41 rule gave 0.55, 0.29, 0.30) lie within one 0.05 step of link / (link + 1.85 x pool rate).
// Three updates at most (after 48, then 96 and 96 more windows), each rounded to 0.05, so a noisy window cannot move
// the share by less than a step and it stops moving after the third.  SAGUARO_PCIE_FRAC_DEFAULT=old keeps the 0.1.41 rule.
// Strata PR #8859's port (opt-in SAGUARO_PCIE_FAST_LINK=1): with the switch on, a fast measured link (>= 20 GB/s,
// and >= 0.75 of the pool's rate) jumps the refined share to 1.0 - past the 0.60 ceiling, zero CPU-pool wakeups
// (saguaro_qfn/core/pcie_fast_link.hpp; the start-up rule jumps the same way, single-GPU only).
struct PcieAuto {
    static constexpr double kPoolFactor = strata::core::kPciePoolFactor;   // the one source (pcie_fast_link.hpp)
    bool on = false;
    double link_gbps = 0.0, blob_bytes = 0.0;
    double mark_ms = 0.0;
    int64_t mark_jobs = 0;
    double acc_ms = 0.0;
    int64_t acc_jobs = 0;
    int acc_win = 0, updates = 0;
    void mark(double ms_run, int64_t jobs) { mark_ms = ms_run; mark_jobs = jobs; }
    /// After a decode window: the new share, or -1 while there is nothing to change.  `tc_us`/`rate` get the reading.
    double window(double ms_run, int64_t jobs, double cur, double* tc_us, double* rate) {
        if (!on) return -1.0;
        acc_ms += ms_run - mark_ms;
        acc_jobs += jobs - mark_jobs;
        mark(ms_run, jobs);
        ++acc_win;
        if (acc_win < (updates == 0 ? 48 : 96)) return -1.0;
        if (acc_jobs < 300) {          // too few missed experts to read the pool's speed (everything hits): look again
            if (acc_win >= 2000) on = false;
            return -1.0;
        }
        const double tc = acc_ms * 1000.0 / (double) acc_jobs;
        acc_ms = 0.0;
        acc_jobs = 0;
        acc_win = 0;
        if (++updates >= 3) on = false;
        if (!(tc > 1.0) || !(blob_bytes > 0.0) || !(link_gbps > 0.0)) return -1.0;
        const double r = blob_bytes / (tc * 1e-6) / 1e9;
        const double f = strata::core::pcie_share_for_fast(link_gbps, r, 0.60, pcie_fast_link_enabled());
        *tc_us = tc;
        *rate = r;
        return std::fabs(f - cur) < 0.025 ? -1.0 : f;
    }
};

}  // namespace strata::platform
