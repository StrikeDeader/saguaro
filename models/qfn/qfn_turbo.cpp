// models/qfn/qfn_turbo.cpp - see qfn_turbo.hpp.
#include "qfn_turbo.hpp"

#include "saguaro_qfn/core/mem_route.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/program/turbo_skip.hpp"
#include "saguaro_qfn/turbo/registry.hpp"

#include <cstdio>
#include <cstdlib>

namespace saguaro::model::qfn {

TurboState::TurboState(LoadState& st, strata::core::Verifier& v)
    : all_in_ram(st.srcp == &*st.arena_src), o(*st.options), g(*st.g), src(*st.src), stages(st.stages), host_res(st.host_res),
      drive(*st.drive), ver(v) {
    if (!all_in_ram && src.complement_ready()) {
        in_ram = [this](int64_t l, int64_t e) { return src.has_resident(l, e); };
        ram_version = [this] { return src.exchanges() + src.ram_adapts(); };
        ram_moves = std::getenv("SAGUARO_RAM_ADAPT") != nullptr;
    }
}

void TurboState::init(strata::core::VerifyHits& vh) {
    // PLAN-turbo-live: the skip tiers this engine routes with.  ram is the residency bar and needs the device
    // table.  ssd adds the RAM tier: the arena holds the whole model in RAM (nothing is read from SSD: a no-op),
    // the resident RAM mode's compact copy IS the tier's fact (mirrored onto every card, and re-uploaded
    // whenever the copy moved), and a plain mmap / page-cache layout has no reliable RAM-tier fact to route on.
    strata::turbo::g_turbo_res = vh.d_res != nullptr;
    if (strata::turbo::g_turbo_res && in_ram) {
        int64_t outside = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const bool held = host_res.size() == (size_t) g.n_layers * (size_t) g.n_expert
                                      ? host_res[(size_t) (l * g.n_expert + e)] >= 0
                                      : true;
                outside += !held && !in_ram(l, e);
            }
        if (outside == 0 && !ram_moves)
            strata::turbo::g_turbo_ssd = 1;   // the copy holds exactly what the GPU does not, and nothing else moves it
        else if (strata::mem_route::routed_cudaMalloc((void**) &d_ram, host_res.size() * sizeof(int32_t)) == cudaSuccess) {
            host_ram.assign(host_res.size(), -1);
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    host_ram[(size_t) (l * g.n_expert + e)] = in_ram(l, e) ? 0 : -1;
            cudaError_t r = cudaMemcpy(d_ram, host_ram.data(), host_ram.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice);
            for (auto& st : stages) {
                const strata::core::OnDevice on(st->dev);
                if (strata::mem_route::routed_cudaMalloc((void**) &st->d_ram, host_ram.size() * sizeof(int32_t)) != cudaSuccess) {
                    r = cudaErrorMemoryAllocation;
                    continue;
                }
                const cudaError_t e1 = cudaMemcpy(st->d_ram, host_ram.data(), host_ram.size() * sizeof(int32_t),
                                                  cudaMemcpyHostToDevice);
                if (r == cudaSuccess) r = e1;
            }
            if (r == cudaSuccess) strata::turbo::g_turbo_ssd = 2;
            else {
                std::fprintf(stderr, "saguaro serve: the RAM-tier mirror for turbo skip=ssd could not be staged: "
                                     "skip=ssd runs exact\n");
                (void) cudaFree(d_ram);
                d_ram = nullptr;
            }
        } else host_ram.clear();
    } else if (strata::turbo::g_turbo_res && all_in_ram)
        strata::turbo::g_turbo_ssd = 1;   // every expert byte is in the arena
    vh.d_ram = d_ram;
    // PLAN-turbo-live: residency must not freeze with skip on: the router counts every pick a skip left out into
    // this device table (native_router.hpp's TurboRoute::skip_usage), and the adaptive tier folds it into its
    // own usage once a round, so hot skipped experts are brought in outside the skipping request's path.
    if (strata::turbo::g_turbo_res && o.adapt_every > 0 && o.adapt_swaps > 0 &&
        strata::mem_route::routed_cudaMalloc((void**) &d_skip_usage, (size_t) (g.n_layers * g.n_expert) * sizeof(float)) == cudaSuccess) {
        if (cudaMemset(d_skip_usage, 0, (size_t) (g.n_layers * g.n_expert) * sizeof(float)) != cudaSuccess)
            d_skip_usage = nullptr;
    } else
        d_skip_usage = nullptr;
    for (auto& st : stages) {
        const strata::core::OnDevice on(st->dev);
        st->d_skip_usage = nullptr;
        if (d_skip_usage != nullptr &&
            strata::mem_route::routed_cudaMalloc((void**) &st->d_skip_usage, (size_t) (g.n_layers * g.n_expert) * sizeof(float)) == cudaSuccess &&
            cudaMemset(st->d_skip_usage, 0, (size_t) (g.n_layers * g.n_expert) * sizeof(float)) == cudaSuccess)
            continue;
        std::fprintf(stderr, "saguaro serve: the skipped-pick usage table could not be staged on CUDA%d: a skipping "
                             "request's picks will not teach the adaptive tier\n", st->dev);
    }
    vh.d_skip_usage = d_skip_usage;
    // PLAN-turbo-live's per-request line: the router counts every decode row with a turbo on into one of 16
    // buckets on its own card (0 = the solo request, 1+slot for a batch window), as [picks, dropped, skipped].
    // The bucket is cleared when the request starts and taken when it ends.
    if (strata::mem_route::routed_cudaMalloc((void**) &d_turbo_stats, kTurboStatsN * sizeof(unsigned long long)) == cudaSuccess &&
        cudaMemset(d_turbo_stats, 0, kTurboStatsN * sizeof(unsigned long long)) == cudaSuccess) {
        for (auto& st : stages) {
            const strata::core::OnDevice on(st->dev);
            st->d_turbo_stats = nullptr;
            if (strata::mem_route::routed_cudaMalloc((void**) &st->d_turbo_stats, kTurboStatsN * sizeof(unsigned long long)) == cudaSuccess &&
                cudaMemset(st->d_turbo_stats, 0, kTurboStatsN * sizeof(unsigned long long)) == cudaSuccess)
                continue;
            std::fprintf(stderr, "saguaro serve: the Turbo counters could not be staged on CUDA%d: those "
                                 "requests will not report a turbo line\n", st->dev);
        }
    } else {
        if (d_turbo_stats != nullptr) (void) cudaFree(d_turbo_stats);
        d_turbo_stats = nullptr;
    }
    vh.turbo_stats = d_turbo_stats;
}

cudaError_t TurboState::ram_upload() {
    // the RAM-tier mirror follows the compact copy (its membership moves only on this thread, between
    // windows: the exchange commits and the RAM-adaptive rounds); the version check keeps that free.
    // The mirror is not the window's business: a failed copy is said once and leaves the bar routing
    // on the last table (as it already does one window deep on the pipelined paths); no request fails
    if (strata::turbo::g_turbo_ssd != 2) return cudaSuccess;
    const int64_t v = ram_version ? ram_version() : 0;
    if (v == ram_ver) return cudaSuccess;
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int64_t e = 0; e < g.n_expert; ++e)
            host_ram[(size_t) (l * g.n_expert + e)] = in_ram(l, e) ? 0 : -1;
    cudaError_t r = cudaMemcpy(d_ram, host_ram.data(), host_ram.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice);
    for (auto& st : stages) {
        const strata::core::OnDevice on(st->dev);
        const cudaError_t e1 = cudaMemcpy(st->d_ram, host_ram.data(), host_ram.size() * sizeof(int32_t),
                                          cudaMemcpyHostToDevice);
        if (r == cudaSuccess) r = e1;
    }
    // the version is only banked when the copy landed: a failed one leaves the mirror stale (skip=ssd
    // then routes on the last table, as on the pipelined windows) and the next upload point retries
    if (r == cudaSuccess) ram_ver = v;
    else if (!ram_mirror_said) {
        ram_mirror_said = true;
        std::fprintf(stderr, "saguaro serve: the RAM-tier mirror for turbo skip=ssd could not be updated: "
                             "skip=ssd routes on the last mirror until a copy lands\n");
    }
    return r;
}

void TurboState::fold_skip_usage() {
    if (d_skip_usage == nullptr || drive.d.usage.empty()) return;
    // fix 5: nothing has routed with skip and nothing may still sit in the table: the zero read (a
    // synchronising D2H, per stage, on the legacy default stream) is new cost a turbo-off engine
    // should not pay per adaptive round
    if (strata::turbo::g_turbo_skip_live.load(std::memory_order_relaxed) == 0 &&
        !strata::turbo::g_turbo_skip_dirty.exchange(false, std::memory_order_relaxed)) return;
    std::vector<float> back(drive.d.usage.size());
    const strata::core::OnDevice on0(ver.device());
    if (cudaMemcpy(back.data(), d_skip_usage, back.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return;
    (void) cudaMemsetAsync(d_skip_usage, 0, back.size() * sizeof(float), ver.stream());
    for (auto& st : stages) {
        const strata::core::OnDevice on(st->dev);
        std::vector<float> sb(back.size());
        if (cudaMemcpy(sb.data(), st->d_skip_usage, sb.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            continue;
        for (size_t i = 0; i < back.size(); ++i) back[i] += sb[i];
        (void) cudaMemsetAsync(st->d_skip_usage, 0, sb.size() * sizeof(float), st->ver.stream());
    }
    for (size_t i = 0; i < back.size(); ++i) drive.d.usage[i] += back[i];
}

void TurboState::take(int bucket, unsigned long long* out) {
    out[0] = out[1] = out[2] = 0;
    if (d_turbo_stats == nullptr || bucket < 0 || bucket >= 16) return;
    std::vector<unsigned long long> v(kTurboStatsN);
    const strata::core::OnDevice on0(ver.device());
    if (cudaMemcpy(v.data(), d_turbo_stats, kTurboStatsN * sizeof(unsigned long long),
                   cudaMemcpyDeviceToHost) == cudaSuccess)
        for (int i = 0; i < 3; ++i) out[i] = v[(size_t) bucket * 3 + i];
    (void) cudaMemsetAsync(d_turbo_stats + (size_t) bucket * 3, 0, 3 * sizeof(unsigned long long), ver.stream());
    for (auto& st : stages) {
        const strata::core::OnDevice on(st->dev);
        if (st->d_turbo_stats == nullptr) continue;
        if (cudaMemcpy(v.data(), st->d_turbo_stats, kTurboStatsN * sizeof(unsigned long long),
                       cudaMemcpyDeviceToHost) == cudaSuccess)
            for (int i = 0; i < 3; ++i) out[i] += v[(size_t) bucket * 3 + i];
        (void) cudaMemsetAsync(st->d_turbo_stats + (size_t) bucket * 3, 0, 3 * sizeof(unsigned long long),
                               st->ver.stream());
    }
}

void TurboState::set_skip(int slot, bool on) {
    if (slot < 0) return;
    if ((size_t) slot >= skip_live.size()) skip_live.resize((size_t) slot + 1, 0);
    char& live = skip_live[(size_t) slot];
    if (on && !live) {
        live = 1;
        strata::turbo::g_turbo_skip_dirty.store(true, std::memory_order_relaxed);
        strata::turbo::g_turbo_skip_live.fetch_add(1, std::memory_order_relaxed);
    } else if (!on && live) {
        live = 0;
        strata::turbo::g_turbo_skip_live.fetch_sub(1, std::memory_order_relaxed);
    }
}

}  // namespace saguaro::model::qfn
