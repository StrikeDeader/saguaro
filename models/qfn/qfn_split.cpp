// models/qfn/qfn_split.cpp - see qfn_split.hpp.  The bodies are generate.cpp's, moved.
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn//core/mem_route.hpp"
#include "qfn_split.hpp"

#include "saguaro_qfn/core/device.hpp"
#include "saguaro_qfn/core/numa_place.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/platform/aux_cpus.hpp"
#include "saguaro_qfn/program/stage_cores.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <utility>

namespace saguaro::model::qfn {

/// Plan v0.3 P6: the pool for a verify window.
void drive_pool_multi(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                      int64_t layer) {
    Drive* t = (Drive*) user;
    t->d.layers = layer;
    const Clock::time_point a = Clock::now();
    strata::core::expert_pool_dispatch_multi(t->d, x_f, ids, n_tok, k, out);
    t->cpu_ms += std::chrono::duration<double, std::milli>(Clock::now() - a).count();
    ++t->calls;
    // the routing trace for the serve path: the same record format drive_pool writes (layer, k, ids, weights),
    // one record per token.  The multi dispatch fuses the router weights into the kernel and does not surface
    // them, so records carry unit weights: tools/make_profile.py ranks pairs by routed frequency, which is the
    // signal that matters; a one-shot --dump-routing run records true weights if a weighted ranking is wanted.
    if (t->routing != nullptr && layer >= 0 && layer < strata::geo::kLayers) {
        for (int64_t tok = 0; tok < n_tok; ++tok) {
            const int32_t rec[2] = {(int32_t) layer, (int32_t) k};
            std::fwrite(rec, sizeof rec, 1, t->routing);
            std::fwrite(ids + tok * k, sizeof(int32_t), (size_t) k, t->routing);
            static const float one[64] = {};   // k <= 64 in a verify window; zeros read as unit weights
            std::fwrite(one, sizeof(float), (size_t) k, t->routing);
        }
    }
}

/// SAGUARO_STAGE_SERVE: a stage Drive's counters and failure move into the base Drive (the one every report reads).
/// Called on the thread that owns the base, while the stage's Drive is idle.
void drive_fold(Drive& from, Drive& to) {
    strata::core::ExpertDispatch& a = from.d;
    strata::core::ExpertDispatch& b = to.d;
    auto add = [](auto& x, auto& y) { y += x; x = 0; };
    add(a.experts, b.experts);
    add(a.missing, b.missing);
    add(a.cache_hits, b.cache_hits);
    add(a.cache_admitted, b.cache_admitted);
    add(a.cache_refused, b.cache_refused);
    add(a.pcie_experts, b.pcie_experts);
    add(a.offload_entries, b.offload_entries);
    add(a.tail_skipped, b.tail_skipped);
    add(a.tail_experts, b.tail_experts);
    add(a.ms_plan, b.ms_plan);
    add(a.ms_actq, b.ms_actq);
    add(a.ms_jobs, b.ms_jobs);
    add(a.ms_run, b.ms_run);
    add(a.cold_zc, b.cold_zc);
    add(a.cold_layers, b.cold_layers);
    add(a.cold_pending, b.cold_pending);
    add(a.cold_ready, b.cold_ready);
    add(a.cold_batches, b.cold_batches);
    add(a.ms_cold_r, b.ms_cold_r);
    add(a.ms_cold_cr, b.ms_cold_cr);
    add(a.ms_cold_cc, b.ms_cold_cc);
    add(a.ms_cold_wait, b.ms_cold_wait);
    add(a.ms_cold_hide, b.ms_cold_hide);
    add(a.stale_x, b.stale_x);
    add(a.multi_misses, b.multi_misses);
    add(a.multi_entries, b.multi_entries);
    add(from.cpu_ms, to.cpu_ms);
    add(from.calls, to.calls);
    if (a.failed && !b.failed) {
        b.failed = true;
        b.fail = a.fail;
        b.fail_layer = a.fail_layer;
        b.fail_expert = a.fail_expert;
    }
    a.failed = false;
    a.fail = nullptr;
}

/// SAGUARO_STAGE_SERVE: what a stage's Drive takes from the base before a window (the base's may change between them).
void drive_sync(Drive& st, const Drive& base) {
    st.d.src = base.d.src;
    st.d.n_expert = base.d.n_expert;
    st.d.host_res = base.d.host_res;
    st.d.dres_check = base.d.dres_check;
    st.d.cache_blob = base.d.cache_blob;
    st.d.split_rows = base.d.split_rows;
}

void drive_pool_split(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                      int64_t layer) {
    SplitDrive* s = (SplitDrive*) user;
    int st = 0;
    while (st + 1 < s->n && layer >= s->end[st]) ++st;
    if (Drive* own = s->own[st]) {   // SAGUARO_STAGE_SERVE: the stage's pool, on this thread; the base keeps the counts
        drive_sync(*own, *s->base);
        own->d.plan = s->plan[st];
        own->d.failed = s->base->d.failed;   // (a failure latches for the rest of the window, as with one Drive)
        drive_pool_stage(own, x_f, ids, n_tok, k, out, layer);
        drive_fold(*own, *s->base);
        return;
    }
    Drive& d = *s->base;
    d.d.plan = s->plan[st];
    d.d.cache_base = s->cache_base[st];
    d.d.cache_slot_off = s->cache_slot_off[st];
    d.d.pcie_num = s->pcie_num[st];
    drive_pool_multi(s->base, x_f, ids, n_tok, k, out, layer);
}

// P4 item 1's seventeenth unit (PLAN-p4-unit-17; the map's M12 leaf, R16): the StageServe / StagePools types -
// the CPU-lane serve thread + the stages sharing the engine's pool, with the spin_pause only they call - moved to
// saguaro_qfn/exec/ (saguaro_qfn/exec/stage_serve.hpp); main() and drive_pool_stage below use them through that header.

/// The pool for a stage Drive's layer (see StagePools), decided per layer.
void drive_pool_stage(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                      int64_t layer) {
    Drive* t = (Drive*) user;
    strata::exec::StagePools<Drive>* g = t->stage != nullptr ? t->stage->group : nullptr;
    if (g == nullptr || g->shared == nullptr) {
        drive_pool_multi(user, x_f, ids, n_tok, k, out, layer);
        return;
    }
    bool alone = true;
    for (const strata::exec::StageServe<Drive>* o : g->stages)
        if (o != t->stage && o->working()) { alone = false; break; }
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    const int64_t quiet = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              strata::kernels::cpu::ExpertPool::kSpinBeforeSleep).count() * 5 / 4;
    if (!alone) {
        g->together_ns.store(now, std::memory_order_relaxed);
        // the engine's pool ran a layer moments ago: its parked workers would spin on the stage pools' cores
        if (now - g->shared_ns.load(std::memory_order_relaxed) < quiet) g->shared->nap();
    }
    if (alone && now - g->together_ns.load(std::memory_order_relaxed) > quiet && g->shared->try_hold()) {   // (one caller at a time: another stage may have just found itself alone)
        strata::kernels::cpu::ExpertPool* own = t->d.pool;
        t->d.pool = g->shared;
        drive_pool_multi(user, x_f, ids, n_tok, k, out, layer);
        t->d.pool = own;
        g->shared_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(),
                           std::memory_order_relaxed);
        g->shared->release_hold();
        g->shared_layers.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    drive_pool_multi(user, x_f, ids, n_tok, k, out, layer);
    g->own_layers.fetch_add(1, std::memory_order_relaxed);
}

// PLAN-bl36: can this card reach that one peer to peer (the DMTP split's tap copies need it)?
bool p2p_ok(int w, int r) {
    if (w == r) return true;
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, w, r) != cudaSuccess || can == 0) return false;
    const strata::core::OnDevice on(w);
    const cudaError_t e = cudaDeviceEnablePeerAccess(r, 0);
    (void) cudaGetLastError();
    return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
}

float* p2p_handoff(int w, int r, size_t bytes) {
    const char* why = nullptr;
    int can = 0;
    float* p = nullptr;
    if (w == r) why = "one device";
    else if (cudaDeviceCanAccessPeer(&can, w, r) != cudaSuccess || can == 0) why = "no peer access";
    if (why == nullptr) {
        const strata::core::OnDevice on(w);
        const cudaError_t e = cudaDeviceEnablePeerAccess(r, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) why = "enabling peer access failed";
    }
    if (why == nullptr) {
        const strata::core::OnDevice on(r);
        if (strata::mem_route::routed_cudaMalloc((void**) &p, bytes) != cudaSuccess || cudaMemset(p, 0, bytes) != cudaSuccess) {
            if (p != nullptr) (void) cudaFree(p);
            p = nullptr;
            why = "no VRAM for it";
        }
    }
    (void) cudaGetLastError();
    const std::string how = p != nullptr ? "in CUDA" + std::to_string(r) + "'s VRAM, peer to peer"
                                         : std::string("through host memory (") + why + ")";
    std::fprintf(stderr, "saguaro serve: SAGUARO_P2P_HANDOFF: CUDA%d -> CUDA%d hands off %s, %.0f KiB\n", w, r,
                 how.c_str(), (double) bytes / 1024.0);
    return p;
}

bool split_handoffs(const std::vector<int>& dev, size_t bytes, bool p2p, bool overlap, SplitHandoffs& out) {
    std::vector<float*>& hand = out.hand;
    hand.assign(dev.size() - 1, nullptr);
    for (size_t b = 0; b < hand.size(); ++b) {
        float*& h = hand[b];
        if (!overlap && p2p && (h = p2p_handoff(dev[b], dev[b + 1], bytes)) != nullptr) continue;   // (the ready flag stays mapped)
        float* hh = nullptr;
        if (strata::mem_route::routed_cudaHostAlloc((void**) &hh, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &h, hh, 0) != cudaSuccess) {
            std::fprintf(stderr, "saguaro serve: the layer-split hand-off allocation failed\n");
            return false;
        }
        std::memset(hh, 0, bytes);
    }
    std::vector<uint32_t*>&hflag_h = out.flag_h, &hflag_d = out.flag_d;
    hflag_h.assign(dev.size() - 1, nullptr);
    hflag_d.assign(dev.size() - 1, nullptr);
    if (overlap)
        for (size_t i = 0; i < hflag_h.size(); ++i) {
            if (strata::core::numa_host_alloc((void**) &hflag_h[i], 64, cudaHostAllocMapped | cudaHostAllocPortable,
                                              strata::core::numa_place_node(dev[i + 1])) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &hflag_d[i], hflag_h[i], 0) != cudaSuccess) {
                std::fprintf(stderr, "saguaro serve: the layer-split hand-off flag allocation failed\n");
                return false;
            }
            std::memset(hflag_h[i], 0, 64);
        }
    return true;
}

bool split_stage_init(int st, GpuStage& gs, const strata::core::ModelGeometry& g, const std::vector<int32_t>& host_res,
                      int64_t blob, strata::core::RemoteExpertOpt* remote, bool batch, size_t graph_limit, int max_t,
                      SplitDrive& d, std::string& err) {
    const strata::core::OnDevice on(gs.dev);
    strata::core::VerifyHits vs;
    vs.d_res = gs.d_res;
    vs.d_ram = gs.d_ram;
    vs.d_skip_usage = gs.d_skip_usage;
    vs.turbo_stats = gs.d_turbo_stats;
    vs.h_res = host_res.empty() ? nullptr : host_res.data();
    vs.cache_base = gs.cache.device_slot(0);
    vs.blob = blob;
    vs.slot_off = gs.cache.slot_offsets();
    vs.n_slots = gs.cache.slots();
    gs.ver.set_remote_expert_opt(remote);
    // --batch-mtp: every stage runs the same 2-rows-per-slot windows as the first (up to kVerifyMaxT
    // rows, the hand-off's size) and bounds its captured batch layouts like the first (below)
    if (batch) gs.ver.set_batch_graph_limit(graph_limit);
    const bool ok_s = gs.ver.init(gs.wt, g, gs.ss, vs, gs.head.loaded() ? &gs.head : nullptr,
                       max_t, err);
    d.cache_base[st] = gs.cache.device_slot(0);
    d.cache_slot_off[st] = gs.cache.slot_offsets();
    d.pcie_num[st] = pcie_num_of(gs.pcie_frac);
    return ok_s;
}

void start_stage_serving(StageServing& s, const StageServeInput& in, const strata::config::Options& o, int64_t n_expert,
                         strata::kernels::cpu::ExpertPool& pool) {
#if defined(__linux__)
    Drive* const base = in.split[0]->base;
    std::vector<int> nodes, layers;
    for (int k = 0; k < in.n; ++k) {
        char bus[64] = {};
        nodes.push_back(cudaDeviceGetPCIBusId(bus, (int) sizeof bus, in.ver(k, 0).device()) == cudaSuccess
                            ? strata::program::pci_numa_node(bus) : -1);
        layers.push_back((int) (in.split[0]->end[k] - (k ? in.split[0]->end[k - 1] : 0)));
    }
    const int host = strata::kernels::cpu::planned_host_core(o.pool_affinity);
    const std::vector<int> allowed = strata::aux_cpus::allowed_cpus();
    const auto node_cores = strata::program::numa_physical_cores(allowed);
    std::map<int, int> sibling;   // =1: a physical core's other hardware thread, for the service threads
    if (!in.split_only && node_cores.count(-1) != 0)
        for (int c : node_cores.at(-1))
            for (int x : strata::program::core_cpus(c))
                if (x != c && std::find(allowed.begin(), allowed.end(), x) != allowed.end()) { sibling[c] = x; break; }
    const auto plan = strata::program::plan_stage_cores(
        nodes, layers, node_cores, host >= 0 ? strata::program::core_cpus(host) : std::vector<int>{},
        o.pool_workers, sibling.empty() ? nullptr : &sibling);
    if (!in.split_only) s.pools.shared = &pool;
    s.pools.stages.reserve((size_t) in.n);
    bool ok = true;
    for (int k = 0; k < in.n && ok; ++k) {
        auto sv = std::make_unique<strata::exec::StageServe<Drive>>();
        sv->group = &s.pools;
        s.pools.stages.push_back(sv.get());
        sv->cores = plan[(size_t) k];
        sv->host_works = !o.no_host_worker;
        sv->tasks = o.pool_tasks;
        sv->serve_fn = &drive_pool_stage;   // (P4 item 1's seventeenth unit: the loop's doorbell server - generate.cpp's drive_pool_stage, the map's R15 - bound here as the moved struct's seam)
        for (int par = 0; par < in.pars; ++par) {   // --pipeline-windows: the odd windows' verifier too
            strata::core::Verifier& vk = in.ver(k, par);
            auto d = std::make_unique<Drive>();
            d->stage = sv.get();
            d->d.n_expert = n_expert;
            d->d.usage_into = &base->d.usage;
            d->d.plan = vk.plan_sink();
            d->d.cache_base = in.split[0]->cache_base[k];
            d->d.cache_slot_off = in.split[0]->cache_slot_off[k];
            d->d.pcie_num = in.split[0]->pcie_num[k];
            drive_sync(*d, *base);
            sv->vers.push_back(&vk);
            sv->drives.push_back(std::move(d));
        }
        sv->start();
        if (!sv->pool_err.empty()) {
            std::fprintf(stderr, "saguaro serve: SAGUARO_STAGE_SERVE: stage %d's pool: %s; off\n", k + 1,
                         sv->pool_err.c_str());
            ok = false;
        }
        s.sv.push_back(std::move(sv));
    }
    if (!ok) {
        s.sv.clear();
        s.pools.stages.clear();
    }
    for (int k = 0; k < (int) s.sv.size(); ++k) {
        strata::exec::StageServe<Drive>& sv = *s.sv[(size_t) k];
        in.split[0]->own[k] = sv.drives[0].get();
        if (in.split[1] != nullptr) in.split[1]->own[k] = sv.drives.back().get();
        for (size_t i = 0; i < sv.vers.size(); ++i) {   // run() and the pipelined windows: served by sv
            Drive* dr = sv.drives[i].get();
            strata::exec::StageServe<Drive>* svp = &sv;
            sv.vers[i]->set_external_server([svp] { svp->wake(); }, [dr, base] {
                drive_fold(*dr, *base);
                drive_sync(*dr, *base);
            }, /*runs=*/in.split_only);
        }
        std::fprintf(stderr, "saguaro serve: SAGUARO_STAGE_SERVE: stage %d (CUDA%d, layers %lld-%lld) %s, %d "
                             "pool workers%s\n", k + 1, in.ver(k, 0).device(),
                     (long long) (k ? in.split[0]->end[k - 1] : 0), (long long) (in.split[0]->end[k] - 1),
                     strata::program::stage_cores_text(sv.cores).c_str(), sv.pool->workers(),
                     sv.host_works ? " + the service thread" : "");
    }
#else   // (the NUMA placement reads Linux's sysfs)
    (void) s, (void) in, (void) o, (void) n_expert, (void) pool;
#endif
}

}  // namespace saguaro::model::qfn
