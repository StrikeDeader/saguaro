// models/qfn/qfn_tier.cpp - see qfn_tier.hpp.
#include "qfn_tier.hpp"
#include "qfn_faults.hpp"
#include "saguaro_qfn/core/capture_lock.hpp"

#include "saguaro_qfn/core/device.hpp"
#include "saguaro_qfn/core/device_error.hpp"
#include "saguaro_qfn/core/dma_batch.hpp"
#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/pcie_fast_link.hpp"
#include "saguaro_qfn/core/route_window.hpp"
#include "saguaro_qfn/kernels/elementwise.hpp"
#include "saguaro_qfn/kernels/verify_kernels.hpp"
#include "saguaro_qfn/obs/batch_stall.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

using strata::platform::PcieAuto;
using strata::platform::pcie_auto_split_ok;

namespace saguaro::model::qfn {

// A file-backed arena on AMD (SAGUARO_ARENA_MMAP; the engine raises ROCclr's pin-in-place threshold, see main): an
// adaptive swap copies one expert straight from the mapped file.  Through ROCclr's staging that copy blocks the host
// (decode windows of 150+ ms); instead the batch's pages are locked here for the async copies and unlocked when they
// have landed (unpin_blobs), so the release that follows can hand them back.  Neighbouring experts share a page and
// a copy from a range only PART of which is registered fails ("invalid argument"), so the page ranges are merged
// first and each merged span is registered once.  A span that does not register is copied through the staging
// path.  Portable: a layer split copies to either card.
// Whether pin_blobs locks anything (AMD on Linux with SAGUARO_ARENA_MMAP=1): the callers only gather the swaps' spans
// then - `blob()` is not free (it counts reads, and the file tier may assemble the blob), so the default runs skip it.
bool pin_blobs_on() {
#if (defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)) && !defined(_WIN32)
    static const bool on = std::getenv("SAGUARO_ARENA_MMAP") && std::getenv("SAGUARO_ARENA_MMAP")[0] == '1';
    return on;
#else
    return false;
#endif
}
// #884 (HIP, opt-in SAGUARO_HIP_ADAPT_KERNEL_COPY=1): an adaptive swap's host-to-device copy as a kernel on the refill stream
// instead of a copy-engine (SDMA) memcpy.  2x RX 6900 XT hung after a long prompt only with the MMQ prompt path, adaptive swaps
// AND SDMA together (any one off avoids it; the barrier packet that never passes is a ROCm-side problem, #884).  This keeps
// the swaps off SDMA without turning SDMA off for the prompt read (HSA_ENABLE_SDMA=0 costs 10-24% of it).  Needs the source to
// be mapped, 16-byte aligned memory (the registered arena); anything else takes the normal cudaMemcpyAsync.
cudaError_t adapt_copy_h2d(void* dst, const void* src, size_t bytes, cudaStream_t st) {
#if defined(SAGUARO_USE_HIP)
    static const bool kernel = [] {
        const char* e = std::getenv("SAGUARO_HIP_ADAPT_KERNEL_COPY");
        const bool on = e != nullptr && e[0] == '1';
        if (on) std::fprintf(stderr, "saguaro: SAGUARO_HIP_ADAPT_KERNEL_COPY=1: adaptive swaps copy with a kernel, not SDMA (#884)\n");
        return on;
    }();
    if (kernel && bytes % 16 == 0 && ((uintptr_t) src & 15) == 0 && ((uintptr_t) dst & 15) == 0) {
        void* dsrc = nullptr;
        if (cudaHostGetDevicePointer(&dsrc, const_cast<void*>(src), 0) == cudaSuccess && dsrc != nullptr) {
            strata::kernels::copy_from_mapped((float*) dst, (const float*) dsrc, (int64_t) (bytes / 4), (void*) st);
            return cudaGetLastError();
        }
        (void) cudaGetLastError();   // not registered / not mapped: the ordinary copy
    }
#endif
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st);
}
int pin_blobs(std::vector<std::pair<uintptr_t, uintptr_t>> r, std::vector<void*>& live) {
    int failed = 0;   // ranges left pageable (a copy from them still works, through the driver's staging)
#if (defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)) && !defined(_WIN32)
    if (!pin_blobs_on() || r.empty()) return 0;
    for (auto& [a, e] : r) { a &= ~(uintptr_t) 4095; e = (e + 4095) & ~(uintptr_t) 4095; }
    std::sort(r.begin(), r.end());
    size_t k = 0;
    for (size_t i = 1; i < r.size(); ++i) {
        if (r[i].first <= r[k].second) r[k].second = std::max(r[k].second, r[i].second);
        else r[++k] = r[i];
    }
    r.resize(k + 1);
    for (const auto& [a, e] : r) {
        if (strata::mem_route::routed_cudaHostRegister((void*) a, (size_t) (e - a), cudaHostRegisterReadOnly | cudaHostRegisterPortable) ==
            cudaSuccess)
            live.push_back((void*) a);
        else {
            (void) cudaGetLastError();
            ++failed;
        }
    }
#else
    (void) r; (void) live;
#endif
    return failed;
}
void unpin_blobs(std::vector<void*>& v) {
    for (void* p : v) (void) strata::mem_route::routed_cudaHostUnregister(p);
    (void) cudaGetLastError();
    v.clear();
}

/// SAGUARO_ADAPT_CHECKRES=1: before a verify window, the device's residency table read back into `back` and
/// compared with the host's (the pool's plan); the mismatched entries, the first ones reported.
int64_t res_check(const int32_t* d_res, const std::vector<int32_t>& host_res, std::vector<int32_t>& back,
                  int64_t n_expert, int64_t window) {
    if (cudaMemcpy(back.data(), d_res, host_res.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "saguaro: res check: the read-back failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 0;
    }
    static int printed = 0;
    int64_t bad = 0;
    for (size_t i = 0; i < host_res.size(); ++i)
        if (back[i] != host_res[i]) {
            ++bad;
            if (printed < 20) {
                ++printed;
                std::fprintf(stderr, "saguaro: res check: window %lld layer %lld expert %lld: host %d, device %d\n",
                             (long long) window, (long long) (i / (size_t) n_expert), (long long) (i % (size_t) n_expert),
                             (int) host_res[i], (int) back[i]);
            }
        }
    return bad;
}

/// The pre-launch hook's patch: the changed entries of the host's residency table (`idx`) as (index, entry) pairs into
/// the mapped `pairs` (room for `cap`); their count, or -1 when they do not fit (then the whole table goes up).
int64_t res_patch_pairs(const std::vector<int32_t>& idx, const std::vector<int32_t>& host_res, int32_t* pairs, size_t cap) {
    if (pairs == nullptr || idx.size() > cap) return -1;
    for (size_t k = 0; k < idx.size(); ++k) {
        pairs[2 * k] = idx[k];
        pairs[2 * k + 1] = host_res[(size_t) idx[k]];
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return (int64_t) idx.size();
}

/// Mapped host memory for res_patch_pairs (portable: every card of a layer split reads it), or null.  The kernels read
/// it at the host's address: each of `devs` (-1: the current device) must map it there, else the whole table goes up.
int32_t* res_pairs_alloc(size_t cap, const std::vector<int>& devs) {
    void* p = nullptr;
    if (strata::mem_route::routed_cudaHostAlloc(&p, cap * 2 * sizeof(int32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    for (int dev : devs) {
        const strata::core::OnDevice on(dev);
        void* d = nullptr;
        if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess || d != p) {
            (void) cudaGetLastError();
            (void) strata::mem_route::routed_cudaFreeHost(p);
            return nullptr;
        }
    }
    return (int32_t*) p;
}

AdaptTier::AdaptTier(saguaro::model::qfn::LoadState& ls, strata::core::Verifier& v)
    : o(*ls.options), g(*ls.g), src(*ls.src), arena_src(*ls.arena_src), srcp(ls.srcp), xcache(*ls.xcache), stages(ls.stages),
      multi_gpu(ls.multi_gpu), host_res(ls.host_res), d_res(ls.d_res), peer(*ls.peer), remote_opt(ls.remote_opt),
      split_search_state(*ls.split_search_state), drive(*ls.drive), profile_loaded(ls.profile_loaded), grouped(ls.grouped),
      ver(v), n_stages(ls.split_devs.empty() ? 1 : (int) ls.split_at.size() + 1) {}

AdaptTier::~AdaptTier() {   // the hooks' captures die before the verifiers
    ver.set_pre_launch(nullptr);
    for (auto& st : stages) st->ver.set_pre_launch(nullptr);
    drive.d.dres_check = nullptr;
    if (res_pairs != nullptr) (void) cudaFreeHost(res_pairs);
}

cudaError_t AdaptTier::res_put(int32_t* dst) {
    const cudaError_t e = cudaMemcpy(dst, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    return e != cudaSuccess ? e : cudaStreamSynchronize(nullptr);
}

bool AdaptTier::init() {
    drive.d.pcie_num = std::max(0, std::min(256, (int) (o.pcie_frac * 256.0 + 0.5)));
    all_experts_resident = !host_res.empty() &&
        std::all_of(host_res.begin(), host_res.end(), [](int32_t r) { return r >= 0; });
    // SAGUARO_ROUTE_TAIL_SKIP=<rank>: OFF by default on every build (D-064): it leaves out experts, which is only ever an explicit
    // choice.  =7: a missed expert that every token of a verify window routes at rank 7 or lower is neither copied nor
    // computed (KL ~0.003-0.006, 0.035 with NVFP4 experts; docs/DETAILS.md).
    if (strata::core::tail_skip_rank() > 0 && !all_experts_resident)
        std::fprintf(stderr, "saguaro serve: SAGUARO_ROUTE_TAIL_SKIP=%d is ON: a missed expert that every token of a verify window routes at rank %d or "
                             "lower is skipped (faster on cards that miss experts, the answers differ slightly); "
                             "take the switch out to turn it off\n", strata::core::tail_skip_rank(), strata::core::tail_skip_rank());
    if (o.adapt_every > 0 && o.adapt_swaps > 0 && !all_experts_resident)
        drive.d.usage.assign((size_t) (g.n_layers * g.n_expert), 0.0f);
    // PLAN-solo-loop-removal step 3: --batch 1 keeps the automatic share (one slot's window carries one request,
    // as the solo loop's did); --batch 2+ stays off it (a mixed window's per-miss timing is not one request's)
    if (o.pcie_frac_auto && !all_experts_resident && o.batch <= 1 && o.peer_device < 0 && (n_stages == 1 || pcie_auto_split_ok())) {
        const auto& pl = strata::kernels::cpu::expert_layout();
        double sum = 0.0;
        for (int64_t l = 0; l < g.n_layers; ++l) sum += (double) pl.blob_bytes(l);
        pcie_auto.on = true;
        pcie_auto.link_gbps = o.pcie_probe_gbps;
        pcie_auto.blob_bytes = g.n_layers > 0 ? sum / (double) g.n_layers : 0.0;
    }
    // #477 --expert-profile-save: what the adaptive tier learned, kept across restarts (opt-in; off: `heat` stays
    // empty and nothing below runs).  It needs the adaptive tier's counts and the residency table.
    if (!o.expert_profile_save.empty() && !all_experts_resident) {
        if (drive.d.usage.empty() || host_res.empty())
            std::fprintf(stderr, "saguaro serve: --expert-profile-save needs the adaptive tier (--adapt-every and "
                                 "--adapt-swaps above 0) and --expert-profile: nothing will be saved\n");
        else
            heat.assign(drive.d.usage.size(), 0.0);
    }
    profile_saved_at = Clock::now();
    if (cudaStreamCreateWithFlags(&adapt_stream, cudaStreamNonBlocking) != cudaSuccess) {
        std::fprintf(stderr, "saguaro serve: cannot create the refill stream\n");
        return false;
    }
    // PLAN-relief-fence-fix-142: one reader-fence hold per swap whose source is latched here and copied
    // later (adapt() runs on its own thread, generate.cpp's "saguaro-adapt", while a K/V grow's give-way runs
    // on whichever thread grew - layer.cpp:1361/1739/1878).  The hold is taken BEFORE blob_stable and drops
    // only once adapt_ev has landed the round's copies (apply_pending), so a relief flipping the offsets
    // between the latch and the copy waits for the DMA instead of discarding under it.
    cudaEventCreateWithFlags(&adapt_ev, cudaEventDisableTiming);
    // 0.1.43 SAGUARO_ADAPT_OVERLAP=1 (adapt_overlap above): the single-GPU, plain-RAM-arena decode loop only
    // #2010: the overlap is opt-in on every backend now, so the off state is the default and has to be visible too.
    // The predicates are side-effect free, so they are read in both states: they name why it could not run.
    const bool aov_want = strata::obs::adapt_overlap();
    const char* aov_why = multi_gpu || !stages.empty() ? "not on a layer split"
                          : peer.valid() ? "not with --peer-device"
                          : remote_opt ? "not with --remote-expert-opt"
                          : o.adapt_async ? "not with --adapt-async"
                          : o.pipeline_windows > 0 ? "not with --pipeline-windows"
                          : pin_blobs_on() ? "not with page-locked swap sources"
                          : strata::core::dma_batch_mode() != 0 ? "not with SAGUARO_DMA_BATCH"
                          : strata::obs::adapt_lag() != 1 || strata::obs::adapt_nowait() ? "not with SAGUARO_ADAPT_LAG / SAGUARO_ADAPT_NOWAIT"
                          // the resident RAM mode is exact too (soft_commit_exchanges) but not a win everywhere: RTX A4000 +7.0%
                          // (5/5 pairs), RTX 3060 on a 46 GB box -2.6% (0/5; the CPU experts and the copies share the RAM bandwidth)
                          : src.complement_ready() && !(std::getenv("SAGUARO_ADAPT_OVERLAP_RESIDENT") &&
                                                        std::getenv("SAGUARO_ADAPT_OVERLAP_RESIDENT")[0] == '1')
                                ? "not in the resident RAM mode unless SAGUARO_ADAPT_OVERLAP_RESIDENT=1"
                          : drive.d.usage.empty() ? "the adaptive tier is off"
                          : nullptr;
    if (aov_want) {
        if (aov_why == nullptr) {
            agate.ticks.resize((size_t) g.n_layers + 1);
            for (int64_t l = 0; l <= g.n_layers; ++l) agate.ticks[(size_t) l] = {&agate, (int32_t) l};
            agate.has.assign((size_t) g.n_layers, 0);
            if (!ver.set_adapt_gate(&agate)) aov_why = "the device-planned layers (SAGUARO_VERIFY_DEVICE_PLAN) are on";
            // #2188: on Windows the default is the host function.  Under WDDM a stream's work sits in the driver's
            // command buffer until something flushes it, and nothing does while the host only spins on the pinned
            // int: the first request stopped with "copies for layer 45 never landed".  SAGUARO_ADAPT_SIGNAL=copy asks
            // for the stream-ordered copy there too (the enqueue then flushes the stream), =host everywhere.
            const char* asig = std::getenv("SAGUARO_ADAPT_SIGNAL");
#if defined(_WIN32)
            const bool sig_copy = asig != nullptr && asig[0] == 'c';
#else
            const bool sig_copy = !(asig != nullptr && asig[0] == 'h');
#endif
            if (aov_why == nullptr && !sig_copy)
                std::fprintf(stderr, "saguaro serve: adaptive overlap signal: host functions%s\n",
                             asig == nullptr ? " (the Windows default, #2188; SAGUARO_ADAPT_SIGNAL=copy: a stream-ordered copy)" : "");
            if (aov_why == nullptr && sig_copy) {
                // the landing of each layer's copies is told by a stream-ordered D2H copy of the layer number into pinned memory
                // (SAGUARO_ADAPT_SIGNAL=host: a host function instead). No callback thread has to be scheduled while the pool's workers spin on every other CPU
                int32_t* vals = nullptr; void* hp = nullptr;
                std::vector<int32_t> iota((size_t) g.n_layers + 1);
                for (size_t i = 0; i < iota.size(); ++i) iota[i] = (int32_t) i;
                if (strata::mem_route::routed_cudaMalloc((void**) &vals, iota.size() * 4) == cudaSuccess &&
                    cudaMemcpy(vals, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess &&
                    strata::mem_route::routed_cudaHostAlloc(&hp, 64, cudaHostAllocPortable) == cudaSuccess) {
                    *(volatile int32_t*) hp = -1;
                    agate.hland = (volatile int32_t*) hp;
                    agate.dvals = vals;
                    std::fprintf(stderr, "saguaro serve: adaptive overlap signal: stream-ordered copies (SAGUARO_ADAPT_SIGNAL=host: a host function)\n");
                } else { (void) cudaGetLastError(); }
            }
        }
        aov = aov_why == nullptr;
        if (aov)
            std::fprintf(stderr, "saguaro serve: adaptive overlap (SAGUARO_ADAPT_OVERLAP=0 turns it off): the adaptive tier's copies land while the next window runs "
                                 "(same tokens, a layer waits for its own copies)\n");
        else if (std::getenv("SAGUARO_ADAPT_OVERLAP") != nullptr)   // the env var was set: say what stopped it
            std::fprintf(stderr, "saguaro serve: SAGUARO_ADAPT_OVERLAP=1 is off: %s\n", aov_why);
    } else
        std::fprintf(stderr, "saguaro serve: adaptive overlap: off%s%s\n",
                     aov_why ? ": " : " (SAGUARO_ADAPT_OVERLAP=1 turns it on)", aov_why ? aov_why : "");
    return true;
}

// PcieAuto after a decode window (the serial loop, 0.1.44 the pipelined one at every verdict, and PLAN-solo-loop-
// removal step 3 the single slot's batch windows in the pump): the share, refined from the CPU pool's speed.  A layer split: every later stage takes the share its own probed link gives against the same pool
// rate, on both parities' routing (the pipelined loop's second verifier).
void AdaptTier::pcie_auto_step(double& req_pcie_frac) {
    if (!pcie_auto.on) return;
    double tc_us = 0.0, rate = 0.0;
    const double nf = req_pcie_frac == o.pcie_frac
                          ? pcie_auto.window(drive.d.ms_run, drive.d.multi_misses, o.pcie_frac, &tc_us, &rate)
                          : (pcie_auto.mark(drive.d.ms_run, drive.d.multi_misses), -1.0);
    if (nf < 0.0) return;
    std::fprintf(stderr, "saguaro serve: PCIe share: the CPU pool takes %.0f us per missed expert (%.1f GB/s of expert bytes), "
                         "the link %.1f GB/s -> pcie_frac %.2f (was %.2f; --pcie-frac N fixes it, "
                         "SAGUARO_PCIE_FRAC_DEFAULT=old keeps the start-up rule)\n",
                 tc_us, rate, pcie_auto.link_gbps, nf, o.pcie_frac);
    o.pcie_frac = nf;
    req_pcie_frac = nf;
    const auto num_of = [](double f) { return std::max(0, std::min(256, (int) (f * 256.0 + 0.5))); };
    drive.d.pcie_num = num_of(nf);
    if (on_stage_share) on_stage_share(0, drive.d.pcie_num);
    for (int st = 1; st < n_stages; ++st) {
        GpuStage& gs = *stages[(size_t) st - 1];
        if (!(gs.link_gbps > 0.0)) continue;
        gs.pcie_frac = std::min(0.60, std::max(0.10, std::round(gs.link_gbps / (gs.link_gbps +
                           PcieAuto::kPoolFactor * rate) * 20.0) / 20.0));
        if (on_stage_share) on_stage_share(st, num_of(gs.pcie_frac));
        std::fprintf(stderr, "saguaro serve: PCIe share: stage %d (link %.1f GB/s) -> pcie_frac %.2f\n", st + 1,
                     gs.link_gbps, gs.pcie_frac);
    }
}

// a layer split's later stages keep a copy of the residency table on their devices, and swap on their own
cudaError_t AdaptTier::res_upload() {   // the first error, every table tried
    cudaError_t r = d_res != nullptr ? res_put(d_res) : cudaSuccess;
    for (auto& st : stages) {
        const strata::core::OnDevice on(st->dev);
        const cudaError_t e = res_put(st->d_res);
        if (r == cudaSuccess) r = e;
    }
    const int rr = ram_upload();   // PLAN-turbo-live: the RAM tier's mirror follows the same
    (void) rr;                             // windows, but its copy is said-once-stale, not this error
    return r;
}

void AdaptTier::apply_pending(bool wait) {
    if (peer.valid()) peer.apply_pending(wait);
    if (pending.empty()) return;
    if (wait) cudaEventSynchronize(adapt_ev);
    else if (cudaEventQuery(adapt_ev) != cudaSuccess) return;
    for (auto& st : stages)
        if (st->adapt_live) {
            if (wait) cudaEventSynchronize(st->adapt_ev);
            else if (cudaEventQuery(st->adapt_ev) != cudaSuccess) return;
        }
    for (auto& st : stages) st->adapt_live = false;
    adapt_holds.clear();   // the round's copies have landed: its reader-fence holds may drop
    unpin_blobs(pin_live);
    src.commit_exchanges();   // the resident RAM mode: the evicted experts take their places in RAM
    for (const auto& [i, slot] : pending) {
        host_res[(size_t) i] = slot;
        srcp->release((int64_t) i / g.n_expert, (int64_t) i % g.n_expert);   // in VRAM now: RAM not needed
    }
    if (drive.d.evict_sync) {   // a failed upload leaves them to the pre-launch hook
        for (const auto& pr : pending) drive.d.res_dirty_idx.push_back(pr.first);
        drive.d.res_dirty = true;
    }
    pending.clear();
    if (swapped)
        for (const Move& m : moves) swapped(m.layer, m.in, m.out);
    moves.clear();
    pending_age = 0;
    agate.active.store(false, std::memory_order_release);   // 0.1.43: the copies have landed (SAGUARO_ADAPT_OVERLAP)
    aflipped = false;
    if (res_upload() == cudaSuccess) {   // the whole table: the hook has nothing left
        drive.d.res_dirty = false;
        drive.d.res_dirty_idx.clear();
    }
}

bool AdaptTier::res_sync(bool check, std::string& e) {
    (void) ram_upload();   // PLAN-turbo-live: the RAM tier's mirror for skip=ssd (a failed copy is said
                           // once inside ram_upload and never fails the window: it is not its business)
    if (drive.d.res_dirty) {
        const int64_t n = res_patch_pairs(drive.d.res_dirty_idx, host_res, res_pairs, kResPatchCap);
        cudaError_t r = cudaSuccess;
        if (n >= 0) {
            if (d_res != nullptr) {
                strata::kernels::res_patch(d_res, res_pairs, (int) n, ver.stream());
                r = cudaGetLastError();
            }
            for (size_t k = 0; k < stages.size() && r == cudaSuccess; ++k) {
                const strata::core::OnDevice on(stages[k]->dev);
                strata::kernels::res_patch(stages[k]->d_res, res_pairs, (int) n, stages[k]->ver.stream());
                r = cudaGetLastError();
            }
        } else {
            r = res_upload();
        }
        if (r != cudaSuccess) {
            e = std::string("the residency table update failed: ") + cudaGetErrorString(r);
            return false;
        }
        drive.d.res_dirty = false;
        drive.d.res_dirty_idx.clear();
    }
    if (!check) return true;
    cudaStreamSynchronize(ver.stream());   // the patches landed (the verifier streams do not block the read)
    for (auto& st : stages) {
        const strata::core::OnDevice on(st->dev);
        cudaStreamSynchronize(st->ver.stream());
    }
    int64_t bad = 0;
    for (auto& st : stages) {   // the later stages' copies first: res_back ends with CUDA0's (the pool's check)
        const strata::core::OnDevice on(st->dev);
        bad += res_check(st->d_res, host_res, res_back, g.n_expert, res_windows);
    }
    bad += res_check(d_res, host_res, res_back, g.n_expert, res_windows);
    ++res_windows;
    res_bad += bad;
    res_bad_windows += bad > 0;
    if ((res_windows & 255) == 0 || (bad > 0 && res_bad_windows <= 4))
        std::fprintf(stderr, "saguaro serve: res check: %lld windows, %lld with mismatches (%lld entries), "
                             "%lld layer-windows with CPU experts and no activation published\n",
                     (long long) res_windows, (long long) res_bad_windows, (long long) res_bad,
                     (long long) drive.d.stale_x);
    return true;
}

void AdaptTier::init_evict_sync(bool serial_windows) {
    // Where the tier does not wait for its copies (SAGUARO_ADAPT_NOWAIT=1, SAGUARO_ADAPT_LAG > 1), its evictions reach
    // the device's tables before the next window: adapt() marks them non-resident at once, apply_pending uploads
    // only when the round's copies land - a window or more later, and until then doorbell_publish_res skips the
    // activation of a layer whose routed experts all look resident, while the pool computes an evicted one from the
    // activation published before.  The hook runs at each verifier's launch; the serial windows (one at a time,
    // the batch windows included, a layer split's stages one after another) take it.
    //   --batch-groups with a layer split launches a group while another is in flight on the other stage, which
    //   waits on this thread: a synchronous upload there could wait on that window, so those verifiers publish
    //   every activation instead (set_always_publish; the device table then decides nothing a stale entry breaks).
    //   --pipeline-windows is exempt: its verifiers always publish, and the tier fences the windows in flight
    //   before it overwrites a slot (adapt_fence).  --adapt-async uploads at each of its steps.
    // SAGUARO_ADAPT_CHECKRES=1 reads the tables back at each launch and compares them with the host's.
    const bool tier_lags = !drive.d.usage.empty() && (strata::obs::adapt_nowait() || strata::obs::adapt_lag() > 1);
    drive.d.evict_sync = serial_windows && tier_lags && strata::obs::adapt_evict_sync();
    if (grouped && tier_lags && strata::obs::adapt_evict_sync()) {
        ver.set_always_publish(true);
        for (auto& st : stages) st->ver.set_always_publish(true);
    }
    res_checking = std::getenv("SAGUARO_ADAPT_CHECKRES") != nullptr && serial_windows;
    if (res_checking) {
        res_back.assign(host_res.size(), 0);
        drive.d.dres_check = res_back.data();
    }
    // The changed entries go up by a kernel on each card's verifier stream, reading them from mapped memory: a
    // synchronous upload waits for the copy engine, which the tier's swaps of the round before still hold (~4 ms
    // on 33 swaps; measured +0.9 ms a chat round).  Too many changes, or no mapped memory: the whole table.
    std::vector<int> res_devs{-1};
    for (auto& st : stages) res_devs.push_back(st->dev);
    res_pairs = drive.d.evict_sync ? res_pairs_alloc(kResPatchCap, res_devs) : nullptr;
    if (drive.d.evict_sync || res_checking) {
        ver.set_pre_launch([&](cudaStream_t, std::string& e) { return res_sync(res_checking, e); });
        for (auto& st : stages) st->ver.set_pre_launch([&](cudaStream_t, std::string& e) { return res_sync(false, e); });
        if (drive.d.evict_sync)
            std::fprintf(stderr, "saguaro serve: the adaptive tier's evictions reach the device's table before the next "
                                 "window (SAGUARO_ADAPT_EVICT_SYNC=0: when its copies land)\n");
    }
}

// the VRAM tier follows the conversation (the same rule as the speculative loop below)
bool AdaptTier::adapt() {
    if (!pending.empty()) return true;   // the previous swaps are still in flight
    adapt_holds.clear();   // (a new round: no previous round's hold may survive it - apply_pending drops them)
    if (lent_landing && lent_landing()) return true;  // lent slots still landing: their experts are not candidates
    fold_skip_usage();   // PLAN-turbo-live: what a skipping request asked for counts too (the tier must not freeze)
    if (remote_opt && !remote_opt->adapt(drive.d.usage, host_res, pending, o.adapt_swaps, *srcp)) return false;
    struct Swap { float gain; int32_t layer, in, out; };
    std::vector<Swap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = drive.d.usage.data() + l * g.n_expert;
        const int32_t* r = host_res.data() + l * g.n_expert;
        for (int32_t e = 0; e < (int32_t) g.n_expert; ++e) {
            if (r[e] < 0) { if (u[e] >= 2.0f && !(peer.valid() && peer.has(l, e)) && !(remote_opt && remote_opt->owns(l, e)) && !helper_holds(l, e)) cand.emplace_back(u[e], e); }
            else vict.emplace_back(u[e], e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + o.adapt_min_gain) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    if ((int) swaps.size() > o.adapt_swaps) swaps.resize((size_t) o.adapt_swaps);
    if (aov) {   // 0.1.43: the copies go in layer order and each layer's landing is told to the verify window
        std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.layer < b.layer; });
        agate.landed.store(-1, std::memory_order_release);
        if (agate.hland != nullptr) *agate.hland = -1;
        agate.has.assign((size_t) g.n_layers, 0);
        for (const Swap& s : swaps) agate.has[(size_t) s.layer] = 1;
    }
    // the copies back read the cache of the card that owns each layer (see resident_stage_swaps)
    auto home_of = [&](int64_t layer) -> SwapHome {
        const int stn = multi_gpu ? strata::exec::stage_of(split_search_state, layer) : 0;
        if (stn > 0) {
            GpuStage* gs = stages[(size_t) stn - 1].get();
            return {&gs->cache, gs->adapt_stream, gs->dev};
        }
        return {&xcache, adapt_stream, -1};
    };
    if (!resident_stage_swaps(src, host_res, g.n_expert, swaps, home_of)) return false;
    adapt_nswaps += (int64_t) swaps.size();   // (read after the thread's join)
    moves.clear();
    if (swapped)
        for (const Swap& s : swaps) moves.push_back({s.layer, s.in, s.out});
    if (pin_blobs_on()) {   // lock the batch's source pages (a file-backed arena on AMD; see pin_blobs)
        std::vector<std::pair<uintptr_t, uintptr_t>> spans;
        for (const Swap& s : swaps)
            if (const uint8_t* b = srcp->blob_stable(s.layer, s.in))
                spans.emplace_back((uintptr_t) b,
                                   (uintptr_t) b + strata::kernels::cpu::expert_layout().blob_bytes(s.layer));
        pin_blobs(std::move(spans), pin_live);
    }
    // --pipeline-windows: windows are in flight while the tier adapts.  The evicted experts stop being planned
    // for the GPU first (the pool computes them on the CPU from the rows every layer publishes, see
    // Verifier::set_always_publish); then every copy into their slots waits until all the work the stages'
    // streams hold now has completed: any window that may still read those slots was launched before this.
    std::vector<int32_t> fenced_slots;
    if (adapt_fence && !swaps.empty()) {
        for (const Swap& s : swaps) {
            const size_t out = (size_t) s.layer * g.n_expert + s.out;
            fenced_slots.push_back(host_res[out]);
            host_res[out] = strata::core::kNotResident;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        adapt_fence();
    }
    bool main_live = false;
    // SAGUARO_DMA_BATCH (F12): the main device's copies as one cudaMemcpyBatchAsync (mode 0: one each)
    const int dma_mode = multi_gpu ? 0 : strata::core::dma_batch_mode();
    std::vector<void*> cp_dst;
    std::vector<const void*> cp_src;
    std::vector<size_t> cp_bytes;
    for (size_t si = 0; si < swaps.size(); ++si) {
        const Swap& s = swaps[si];
        if (aov && (si == 0 || swaps[si - 1].layer != s.layer)) {
            // test hook (SAGUARO_ADAPT_OVERLAP_SLOW_US=N): a slow link, to make the windows wait for the copies
            static const int slow_us = [] { const char* e = std::getenv("SAGUARO_ADAPT_OVERLAP_SLOW_US"); return e ? std::atoi(e) : 0; }();
            static int slow_arg = slow_us;
            if (slow_us > 0)
                cudaLaunchHostFunc(adapt_stream, [](void* p) { std::this_thread::sleep_for(std::chrono::microseconds(*(int*) p)); }, &slow_arg);
        }
        const size_t in = (size_t) s.layer * g.n_expert + s.in, out = (size_t) s.layer * g.n_expert + s.out;
        const int32_t slot = fenced_slots.empty() ? host_res[out] : fenced_slots[si];
        // PLAN-relief-fence-fix-142: hold BEFORE the latch - the pointer is issued later (adapt_copy_h2d or
        // the copy_blobs batch below), and a relief on another thread may flip the offsets in between
        adapt_holds.push_back(srcp->mark_reads_async());
        const uint8_t* b = srcp->blob_stable(s.layer, s.in);
        const int stn = multi_gpu ? strata::exec::stage_of(split_search_state, s.layer) : 0;   // the swap stays in the layer's own cache
        GpuStage* gs = stn > 0 ? stages[(size_t) stn - 1].get() : nullptr;
        const strata::core::OnDevice on(gs ? gs->dev : -1);
        if (dma_mode != 0 && slot >= 0 && b != nullptr) {
            cp_dst.push_back(xcache.device_slot(slot));
            cp_src.push_back(b);
            cp_bytes.push_back((size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.layer));
            main_live = true;
            host_res[out] = strata::core::kNotResident;
            srcp->prefetch(s.layer, s.out);
            pending.emplace_back((int32_t) in, slot);
            continue;
        }
        if (slot < 0 || b == nullptr ||
            adapt_copy_h2d(gs ? gs->cache.device_slot(slot) : xcache.device_slot(slot), b,
                           (size_t) strata::kernels::cpu::expert_layout().blob_bytes(s.layer),
                           gs ? gs->adapt_stream : adapt_stream) != cudaSuccess) {
            std::fprintf(stderr, "saguaro serve: adaptive swap copy failed (layer %d, slot %d, pinned %d): %s\n",
                         (int) s.layer, (int) slot, pin_live.empty() ? 0 : 1, cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        if (gs) gs->adapt_live = true;
        else main_live = true;
        host_res[out] = strata::core::kNotResident;   // evicted now: the CPU computes it meanwhile
        srcp->prefetch(s.layer, s.out);   // a file-backed arena released its pages: read them back ahead
        pending.emplace_back((int32_t) in, slot);      // resident once the copy has landed
        if (aov && (si + 1 == swaps.size() || swaps[si + 1].layer != s.layer) &&
            (agate.hland != nullptr
                 ? cudaMemcpyAsync((void*) agate.hland, agate.dvals + s.layer, 4, cudaMemcpyDeviceToHost, adapt_stream)
                 : cudaLaunchHostFunc(adapt_stream, [](void* p) {
                auto* t = (strata::core::AdaptGate::Tick*) p;
                int32_t cur = t->gate->landed.load(std::memory_order_relaxed);
                while (cur < t->layer && !t->gate->landed.compare_exchange_weak(cur, t->layer, std::memory_order_release)) {}
            }, &agate.ticks[(size_t) s.layer])) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaStreamSynchronize(adapt_stream);   // no callback: wait here, the gate opens at once
            agate.landed.store((int32_t) g.n_layers, std::memory_order_release);
        }
    }
    if (drive.d.evict_sync && !swaps.empty()) {   // the evicted ones are misses now (see the pre-launch hook)
        for (const Swap& s : swaps) drive.d.res_dirty_idx.push_back((int32_t) (s.layer * g.n_expert + s.out));
        drive.d.res_dirty = true;
    }
    if (!cp_dst.empty() && strata::core::copy_blobs(cp_dst.data(), cp_src.data(), cp_bytes.data(), cp_dst.size(),
                                                    adapt_stream, dma_mode) != cudaSuccess) {
        std::fprintf(stderr, "saguaro serve: adaptive swap copy failed (batched): %s\n",
                     cudaGetErrorString(cudaGetLastError()));
        return false;
    }
    if (!swaps.empty()) cudaEventRecord(adapt_ev, adapt_stream);
    // #2188: hand the copies and their landing signals to the GPU now.  WDDM batches a stream's work until a
    // driver call flushes it, and the verify window only spins on the pinned int (Linux submits at once: no-op)
    if (aov && agate.hland != nullptr && !swaps.empty()) (void) cudaStreamQuery(adapt_stream);
    (void) main_live;
    for (auto& st : stages)
        if (st->adapt_live) {
            const strata::core::OnDevice on(st->dev);
            cudaEventRecord(st->adapt_ev, st->adapt_stream);
        }
    // #477: the routing counted since the start (each count adds up to 1 / (1 - --adapt-decay) over its
    // decays: the sum is proportional to the routing itself) - only with --expert-profile-save, else `heat`
    // is empty
    for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) drive.d.usage[i];
    if (peer.valid()) {                   // multi-GPU: the peer takes the next most-routed CPU misses
        std::vector<int32_t> r0 = host_res;
        for (const auto& [i, slot] : pending) r0[(size_t) i] = slot;   // swapped into the primary already
        std::string perr;
        if (!peer.adapt(drive.d.usage.data(), r0.data(),
                        o.peer_adapt_swaps >= 0 ? o.peer_adapt_swaps : o.adapt_swaps, perr)) {
            std::fprintf(stderr, "saguaro serve: %s\n", perr.c_str());
            return false;
        }
    }
    for (float& v : drive.d.usage) v *= o.adapt_decay;
    return true;
}

// #477: write the learned profile (between requests and at QUIT: a prompt's lent slots are back by then).
// A swap still in flight counts as done - its expert is resident once the copy lands.  `why`: for the log.
void AdaptTier::save_profile(const char* why) {
    if (heat.empty()) return;
    std::vector<uint8_t> resident(host_res.size(), 0);
    for (size_t i = 0; i < host_res.size(); ++i) resident[i] = host_res[i] >= 0;
    for (const auto& p : pending) resident[(size_t) p.first] = 1;
    if (async_resident) async_resident(resident);   // --adapt-async: the same for a round past its step 2
    std::string e;
    const auto ranked = strata::core::rank_learned_profile(g.n_layers, g.n_expert, resident, heat,
                                                           profile_loaded);
    if (strata::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
        std::fprintf(stderr, "saguaro serve: expert profile saved to %s (%s)\n", o.expert_profile_save.c_str(),
                     why);
    else
        std::fprintf(stderr, "saguaro serve: the expert profile was not saved: %s\n", e.c_str());
    profile_saved_at = Clock::now();
}

bool TierLoop::init() {
    if (!tier.init()) return false;
    tier.init_evict_sync(true);
    pcie_frac_ = st_.options->pcie_frac;
    return true;
}

bool TierLoop::join() {
    if (thr_.joinable()) thr_.join();
    return ok_;
}

bool TierLoop::quiesce() {
    if (!join()) return false;
    strata::core::device_sync();
    tier.apply_pending(true);
    return true;
}

bool TierLoop::before_window(std::string& err) {
    if (!join()) {
        err = "an adaptive refill failed";
        return false;
    }
    strata::core::FileExpertSource& src = *st_.src;
    if (strata::obs::adapt_nowait()) tier.apply_pending(false);
    else if (tier.aov && !tier.pending.empty() && !tier.aflipped) {
        // 0.1.43 SAGUARO_ADAPT_OVERLAP: the tables take the swaps now, exactly where the wait would have ended;
        // the copies still landing are waited for per layer inside the window (AdaptGate)
        if (src.complement_ready() && !src.soft_commit_exchanges()) {
            tier.apply_pending(true);   // not possible here: the plain wait
        } else {
            for (const auto& [i, slot] : tier.pending) st_.host_res[(size_t) i] = slot;
            tier.res_upload();
            tier.aflipped = true;
            ++tier.aov_flips;
            tier.agate.active.store(true, std::memory_order_release);
        }
    }
    else if (tier.pending.empty() || ++tier.pending_age >= strata::obs::adapt_lag()) tier.apply_pending(true);
    return true;
}

void TierLoop::window_ran() {
    ++ran_;
    if (tier.aflipped) tier.apply_pending(true);   // 0.1.43: every layer's copies were waited for in the window; the bookkeeping now
}

void TierLoop::round() {
    const strata::config::Options& o = *st_.options;
    // (a step may be several windows: every one counts, as saguaro-qfn's)
    if (!st_.drive->d.usage.empty() && !thr_.joinable() && round_due(seen_, ran_, o.adapt_iv(seen_)))
        thr_ = std::thread([this] {
            strata::platform::name_this_thread("saguaro-adapt");
            strata::aux_cpus::pin_current_thread();
            ok_ = tier.adapt();
            ++rounds_;
            swaps_ = tier.adapt_nswaps;
        });
    seen_ += ran_;
    ran_ = 0;
    tier.pcie_auto_step(pcie_frac_);
}

void TierLoop::profile_due() {
    const double every = st_.options->expert_profile_save_min;
    if (every > 0 && std::chrono::steady_clock::now() - tier.profile_saved_at >= std::chrono::duration<double>(every * 60.0))
        save_profile("periodic");
}

std::string TierLoop::told() {
    const int64_t r = rounds_, s = swaps_;
    const std::string line = "; adaptive tier: " + std::to_string(r - told_rounds_) + " rounds, " + std::to_string(s - told_swaps_) + " experts swapped in";
    told_rounds_ = r, told_swaps_ = s;
    return line;
}

void TierLoop::save_profile(const char* why) {
    if (join()) tier.save_profile(why);
}

}  // namespace saguaro::model::qfn
