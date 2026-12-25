// src/platform/pcie_probe.cpp - the map's M2 (platform/): R25's PCIe/pool probes + the warm-thread globals moved
// verbatim out of generate.cpp's anonymous namespace (include/saguaro_qfn/platform/pcie_probe.hpp declares them; PcieAuto
// rides the header).  The bodies are the moved ones; the only rewrites are the five dropped `static` keywords (the
// external linkage these names carry now - the verbatim check lists them) and the file-scope Clock alias the probe's
// Windows-HIP arm reads (generate.cpp's own alias, moved with the code).  WarmJoin / g_warm_join stay here:
// generate.cpp names neither, and the join runs at exit exactly as it did.
#include "saguaro_qfn/platform/pcie_probe.hpp"

#include "saguaro_qfn/core/capture_lock.hpp"   // strata::core::device_sync (the probe's Windows-HIP arm)
#include "saguaro_qfn/core/device.hpp"         // the CUDA runtime's device queries (cudaGetDevice, the property readers)
#include "saguaro_qfn/core/expert_source.hpp"  // strata::core::ExpertSource::blob (measure_pool_affinity's timed reads)
#include "saguaro_qfn/core/mem_route.hpp"      // strata::mem_route::routed_cuda* (the probe's pinned 1 GiB)
#include "saguaro_qfn/core/pcie_fast_link.hpp" // strata::core::pcie_fast_link_on / pcie_share_for_fast (the two readers)
#include "saguaro_qfn/kernels/cpu/expert.hpp"        // strata::kernels::cpu::ActQ / act_quant_any (the measure's rows)
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp" // strata::kernels::cpu::expert_layout / ExpertLayout / q2_native_kernels (the measure's layers)
#include "saguaro_qfn/kernels/cpu/native_expert.hpp" // strata::kernels::cpu::native_quant_act / kNativeActBytes (the measure's rows)
#include "saguaro_qfn/kernels/cpu/pool.hpp"          // strata::kernels::cpu::ExpertPool + the layout / topology readers
#include "saguaro_qfn/kernels/gfx_arch.hpp"    // strata::kernels::gfx_arch_is_gfx12_wmma (decode_defaults_arch_ok)

#include <algorithm>   // std::max / std::min / std::sort (the probe's fastest burst, the medians)
#include <chrono>      // std::chrono::steady_clock (Clock: the probe's Windows-HIP arm + the pool timing)
#include <cmath>       // std::sin (measure_pool_affinity's timed rows)
#include <cstdint>     // int64_t (the measure's layer count)
#include <cstdio>      // std::fprintf / std::snprintf (the two saying lines + the samples buffer)
#include <cstdlib>     // std::getenv / std::atoi / std::strcmp (the three switch readers)
#include <cstring>     // std::memset (the probe faults the pages in)
#include <string>      // std::string (the probe's samples out-param)
#include <thread>      // std::thread (g_warm_thr + WarmJoin's join)
#include <vector>      // std::vector (the probe's blobs, the pool's rows)

using Clock = std::chrono::steady_clock;   // generate.cpp's alias, moved with the code (the probe's Windows-HIP arm)

namespace strata::platform {

/// 0.1.43 (HIP, opt-in SAGUARO_PCIE_AUTO_SPLIT=1): PcieAuto also refines a layer split's shares, each stage by its own probed link.
bool pcie_auto_split_ok() {
    static const bool on = [] { const char* v = std::getenv("SAGUARO_PCIE_AUTO_SPLIT"); return v != nullptr && std::atoi(v) != 0; }();   // opt-in until measured (HIP)
    return on;
}

/// Strata PR #8859's port (opt-in SAGUARO_PCIE_FAST_LINK=1, default off until the card A/B): the fast-link rule
/// (saguaro_qfn/core/pcie_fast_link.hpp) - on a discrete card whose measured link is fast (>= 20 GB/s, and >= 0.75 of
/// the CPU pool's rate when PcieAuto refines), the start-up rule and PcieAuto jump pcie_frac to 1.0: the GPU
/// reads every missed expert over the link and the pool is never woken for the 1-2 experts the ceiling leaves
/// over (Strata measured +18..57% on UD-Q4_K_XL, +36..47% on IQ3_S, a 16 GB PCIe x16 card at 28.9 GB/s).  The
/// discrete gate is the primary device's own - Strata keeps integrated cards (APUs) unchanged - read the way
/// the tree reads it (cudaDeviceGetAttribute's ABI-stable cudaDevAttrIntegrated on CUDA, #542; the device
/// property on HIP, the igpu sites'); a failed query or an unset switch keeps the rule off.
bool pcie_fast_link_enabled() {
#ifdef SAGUARO_GPU_METAL
    return false;   // Metal is untouched: the switch stays unread there, as if the feature did not exist
#else
    static const bool on = [] {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
#if defined(SAGUARO_USE_HIP)
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        return strata::core::pcie_fast_link_on(p.integrated == 0, std::getenv("SAGUARO_PCIE_FAST_LINK"));
#else
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        return strata::core::pcie_fast_link_on(integrated == 0, std::getenv("SAGUARO_PCIE_FAST_LINK"));
#endif
    }();
    return on;
#endif
}

// 0.1.43: the HIP defaults of the decode speed push (route tail skip, measured PCIe share) were measured on gfx1201 (Radeon AI PRO
// R9700) and apply on gfx1200 / gfx1201 only; every other AMD part (gfx11, gfx906, ...) keeps its earlier behaviour.  CUDA: always true.
[[maybe_unused]] bool decode_defaults_arch_ok() {
#if defined(SAGUARO_USE_HIP)
    int dev = 0;
    cudaDeviceProp p{};
    return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
           strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
#else
    return true;
#endif
}

/// 0.1.44: the pipelined decode puts the drafter on the first stage's card by default where it was measured (gfx12; the HIP builds
/// only).  SAGUARO_MTP_STAGE0=0 / 1 decides either way.
[[maybe_unused]] bool mtp_first_default_on() {
#if defined(SAGUARO_USE_HIP)
    return decode_defaults_arch_ok();
#else
    return false;
#endif
}

// HIP outside gfx12: the same refinement, opt-in with SAGUARO_PCIE_FRAC_DEFAULT=auto (#2224).  Its author gate-measured it on an
// RX 7900 XTX (gfx1100) as "no regression" only (4 alternating starts at 64K, prefill 2189 base vs 2180 with it, decode 65.4 vs
// 65.4; under serve the share refines 0.55 -> 0.25 from the pool's 42-45 us/missed expert and the probed 28.4-28.5 GB/s link);
// a second report (2x RX 7900 GRE) found it never engages there (95-98% of the experts cached).  The gain is measured only on
// gfx1201 (where it is the default, decode_defaults_arch_ok), so the other parts keep the fixed share unless asked.
[[maybe_unused]] bool pcie_auto_fork_arch_ok() {
#if defined(SAGUARO_USE_HIP)
    const char* pfd = std::getenv("SAGUARO_PCIE_FRAC_DEFAULT");
    return pfd != nullptr && std::strcmp(pfd, "auto") == 0;
#else
    return false;
#endif
}

// The effective host->device bandwidth of the PCIe link: copies from pinned host memory, as the expert arena's
// reads are.  The native default share (0.55) was measured on x16 links (~26-28 GB/s); a x8 card in a x8 slot
// carries about half of that.  Returns < 0 when the probe cannot run (then the caller keeps the default).
//
// #485: a single timed burst read an x16 PCIe 4 link (RTX A3000 laptop) at 18.5, 6.9 and 5.8 GB/s in three starts -
// a link still in a low-power state, other DMA, a context not yet up to speed - and the low reading set the share.
// Such a disturbance only ever slows a copy: nothing makes a correctly timed copy faster than the link carries.  So
// the same 1 GiB is now copied as four bursts of 256 MiB, timed one by one, and the fastest is the link's figure (the
// median would still follow a disturbance that lasts through half the bursts).  Each burst takes ~10 ms on an x16
// PCIe 4 link, so the probe takes no longer than the one 1 GiB burst did.  `samples`, when given, gets every
// burst's reading for the log.
double g_last_h2d_gbps = -1.0;   // the last probe's reading, for the prompt planner (#2824)
double probe_pcie_h2d_gbps(std::string* samples) {
    constexpr size_t kBytes = 256ull << 20;
    constexpr int kBursts = 4;
    void* h = nullptr;
    void* d = nullptr;
    if (strata::mem_route::routed_cudaMallocHost(&h, kBytes) != cudaSuccess) return -1.0;
    if (strata::mem_route::routed_cudaMalloc(&d, kBytes) != cudaSuccess) {
        (void) strata::mem_route::routed_cudaFreeHost(h);
        return -1.0;
    }
    std::memset(h, 0, kBytes);   // fault the pages in before timing
    cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice);   // warmup: context up, copy engine primed
    float ms[kBursts] = {};
#if defined(SAGUARO_USE_HIP) && defined(_WIN32)
    // Windows HIP: the events do not bracket the copies there (an RX 6800 read 3,300-26,000 GB/s, so every link kept
    // the x16 share), so each burst is timed on the host between two synchronizes: 256 MiB takes ~10 ms, so the
    // synchronize around it hardly matters
    bool ok = strata::core::device_sync() == cudaSuccess;
    for (int b = 0; b < kBursts && ok; ++b) {
        const Clock::time_point t0 = Clock::now();
        cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice);
        ok = strata::core::device_sync() == cudaSuccess;
        ms[b] = (float) std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
#else
    // the bursts run back to back on the stream, an event between each two
    cudaEvent_t ev[kBursts + 1];
    int n_ev = 0;
    while (n_ev <= kBursts && cudaEventCreate(&ev[n_ev]) == cudaSuccess) ++n_ev;
    bool ok = n_ev == kBursts + 1;
    if (ok) {
        cudaEventRecord(ev[0]);
        for (int b = 0; b < kBursts; ++b) {
            cudaMemcpyAsync(d, h, kBytes, cudaMemcpyHostToDevice);
            cudaEventRecord(ev[b + 1]);
        }
        ok = cudaEventSynchronize(ev[kBursts]) == cudaSuccess;
        for (int b = 0; b < kBursts && ok; ++b) ok = cudaEventElapsedTime(&ms[b], ev[b], ev[b + 1]) == cudaSuccess;
    }
    for (int i = 0; i < n_ev; ++i) cudaEventDestroy(ev[i]);
#endif
    double bw = -1.0;
    if (samples != nullptr) samples->clear();
    for (int b = 0; b < kBursts && ok; ++b) {
        const double s = ms[b] > 0.01f ? (double) kBytes / (ms[b] * 1e-3) / 1e9 : -1.0;
        bw = std::max(bw, s);
        if (samples != nullptr) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%s%.1f", b == 0 ? "" : " ", s);
            *samples += buf;
        }
    }
    if (!ok) (void) cudaGetLastError();
    (void) strata::mem_route::routed_cudaFree(d);
    (void) strata::mem_route::routed_cudaFreeHost(h);
    if (bw > 0.0) g_last_h2d_gbps = bw;
    return bw;
}

// The PCIe share of the missed experts for a link measured at `gbps`: `base` (the share measured on x16 links) from
// 20 GB/s up, and below that in proportion to the bandwidth, so the time the link spends on its share stays about
// what the x16 share costs.  Continuous (#485): before, 19.9 GB/s gave 0.42 and 20.0 the full 0.55 (and 4.0 GB/s
// gave 0.08, 3.9 none), so a reading near either edge moved the share by a quarter of its range.  From 20 GB/s up
// (an x16 PCIe 4/5 link: ~26-28 GB/s) the share is unchanged.
double pcie_frac_for_gbps(double gbps, double base) {
    return gbps <= 0.0 ? base : base * std::min(1.0, gbps / 20.0);
}

// --pool-affinity measure: `all` against `p-cores` on a hybrid CPU, timed on this pack's own experts.
//
// The pool's default layout puts a worker on every physical core, and a layer's experts are done when the slowest
// worker is.  Measured on a Core i7-13700K (8 P + 8 E), IQ3_XXS, RTX 5090, same prompt and build: `all` (15 workers)
// spent 6.7 ms per verify window in the pool and decoded 148 tok/s, `p-cores` (7 workers) 2.2 ms and 188-191 tok/s;
// in an earlier run of the same day `all` took 2.4 ms, so the difference is not constant.  Hence a measurement at
// start and not a rule.
//
// What is timed is the decode's own call: two missed experts of four tokens per layer (run_split_multi_native on
// blobs from the arena), every layer in turn, with the host spinning ~150 us between two layers as it does on the
// GPU's flags.  The two layouts take turns in kBlocks blocks and the medians are compared; `p-cores` is taken
// unless `all` is more than 10% faster (fewer threads wait on fewer cores when the two are close).  The layout
// changes no result, only where threads run.  It is one reading at start and is not repeated: on the same PC one
// server start in four read `all` as the faster layout (6.6 ms against 8.6), where the others read it 2.4 to 4 times
// slower.
strata::kernels::cpu::PoolAffinity measure_pool_affinity(strata::core::ExpertSource* src, int workers, bool host_works,
                                                         int tasks) {
    namespace cpu = strata::kernels::cpu;
    using Clock = std::chrono::steady_clock;
    const cpu::ExpertLayout& lay = cpu::expert_layout();
    const cpu::CpuTopology topo = cpu::detect_cpu_topology(true, cpu::PoolAffinity::PCores);
    if (!topo.is_hybrid) {
        std::fprintf(stderr, "saguaro generate: --pool-affinity measure: this CPU is not a hybrid one; the layout stays all\n");
        return cpu::PoolAffinity::All;
    }
    constexpr int kExperts = 2, kTok = 4, kRounds = 10, kBlocks = 3;
    const int64_t nl = lay.n_layers;
    std::vector<const uint8_t*> blobs((size_t) nl * kExperts, nullptr);
    bool have = src != nullptr && lay.native && (int64_t) lay.fmt.size() >= nl && nl > 0;
    uint32_t seed = 12345u;
    for (int64_t l = 0; have && l < nl; ++l)
        for (int j = 0; j < kExperts; ++j) {
            seed = seed * 1664525u + 1013904223u;
            const uint8_t* b = src->blob(l, (int64_t) ((seed >> 8) % (uint32_t) lay.n_expert));
            if (b == nullptr) { have = false; break; }
            blobs[(size_t) l * kExperts + (size_t) j] = b;
        }
    if (!have) {
        std::fprintf(stderr, "saguaro generate: --pool-affinity measure needs a native pack with its experts in RAM; "
                             "the layout stays all\n");
        return cpu::PoolAffinity::All;
    }
    std::vector<uint8_t> nact((size_t) nl * kTok * cpu::kNativeActBytes);
    std::vector<cpu::ActQ> qact((size_t) nl * kTok);
    std::vector<float> x((size_t) cpu::H), out((size_t) kExperts * kTok * cpu::H);
    for (int64_t l = 0; l < nl; ++l)
        for (int t = 0; t < kTok; ++t) {
            for (int i = 0; i < cpu::H; ++i) x[(size_t) i] = std::sin((float) (i + 13 * t + 7 * (int) l) * 0.031f);
            const size_t at = (size_t) l * kTok + (size_t) t;
            if (cpu::q2_native_kernels(lay.fmt[(size_t) l].gu_type)) cpu::act_quant_any(x.data(), cpu::H, qact[at]);
            else cpu::native_quant_act(lay.fmt[(size_t) l], x.data(), nact.data() + at * cpu::kNativeActBytes);
        }
    int n_workers[2] = {0, 0};
    auto block = [&](cpu::PoolAffinity aff, int which) -> double {
        cpu::ExpertPool pool(workers, /*pin=*/true, host_works, aff, tasks);
        n_workers[which] = pool.workers();
        const int host = cpu::planned_host_core(aff);
        cpu::ThreadAffinity prev;
        if (host >= 0) prev = cpu::pin_current_thread(host);
        cpu::ExpertJobMulti jobs[kExperts];
        double ms = 0.0;
        for (int r = -1; r < kRounds; ++r)   // round -1 is not timed: the workers start and the rows are touched
            for (int64_t l = 0; l < nl; ++l) {
                for (int j = 0; j < kExperts; ++j) {
                    jobs[j].blob = blobs[(size_t) l * kExperts + (size_t) j];
                    jobs[j].nt = kTok;
                    for (int t = 0; t < kTok; ++t) {
                        const size_t at = (size_t) l * kTok + (size_t) t;
                        jobs[j].act[t] = &qact[at];
                        jobs[j].nact[t] = nact.data() + at * cpu::kNativeActBytes;
                        jobs[j].out[t] = out.data() + ((size_t) j * kTok + (size_t) t) * cpu::H;
                    }
                }
                const Clock::time_point t0 = Clock::now();
                pool.run_split_multi_native(lay.fmt[(size_t) l], jobs, kExperts);
                const Clock::time_point t1 = Clock::now();
                if (r >= 0) ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                while (std::chrono::duration<double, std::micro>(Clock::now() - t1).count() < 150.0) {}
            }
        if (host >= 0) cpu::restore_thread_affinity(prev);
        return ms / kRounds;
    };
    double all_ms[kBlocks], p_ms[kBlocks];
    for (int b = 0; b < kBlocks; ++b) {
        all_ms[b] = block(cpu::PoolAffinity::All, 0);
        p_ms[b] = block(cpu::PoolAffinity::PCores, 1);
    }
    std::sort(all_ms, all_ms + kBlocks);
    std::sort(p_ms, p_ms + kBlocks);
    const double a = all_ms[kBlocks / 2], p = p_ms[kBlocks / 2];
    const bool take_p = p <= a * 1.10;
    std::fprintf(stderr, "saguaro generate: --pool-affinity measure: %d experts x %d tokens per layer over %lld layers: "
                         "all (%d workers) %.2f ms, p-cores (%d workers) %.2f ms (medians of %d) -> %s\n",
                 kExperts, kTok, (long long) nl, n_workers[0], a, n_workers[1], p, kBlocks, take_p ? "p-cores" : "all");
    return take_p ? cpu::PoolAffinity::PCores : cpu::PoolAffinity::All;
}

// HIP: the thread that warms hipBLAS's libraries while the expert arena loads (see warm_gemm_libraries); joined at exit.
std::thread g_warm_thr;
struct WarmJoin { ~WarmJoin() { if (g_warm_thr.joinable()) g_warm_thr.join(); } } g_warm_join;

}  // namespace strata::platform
