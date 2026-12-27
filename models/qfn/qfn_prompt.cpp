// models/qfn/qfn_prompt.cpp - see qfn_prompt.hpp.
#include "qfn_prompt.hpp"

#include "../../engines/qfn/src/program/load_helpers.hpp"
#include "saguaro_qfn/core/host_pressure.hpp"
#include "saguaro_qfn/core/emulate.hpp"
#include "saguaro_qfn/core/read_backing.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/numa_place.hpp"
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp"
#include "saguaro_qfn/platform/host_telemetry.hpp"
#include "saguaro_qfn/platform/pcie_probe.hpp"
#include "saguaro_qfn/prefill/share_rules.hpp"
#include "saguaro_qfn/program/prefill_plan.hpp"
#include "saguaro_qfn/program/short_reads.hpp"
#include "saguaro_qfn/program/split_ring.hpp"
#include "saguaro_qfn/program/split_rules.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace saguaro::model::qfn {

namespace short_reads = strata::program::short_reads;
using strata::program::load::mem_mark;
using strata::program::load::rss_probe;
using strata::platform::g_last_h2d_gbps;

bool refill_blocking() {
    static const bool v = std::getenv("SAGUARO_REFILL_BLOCKING") != nullptr;
    return v;
}

// SAGUARO_REFILL_PARTS=1 (gfx1151's table): a lent slot of a GGUF read in place is refilled from the pieces in the mapping.
bool refill_parts() {
    static const bool v = [] { const char* e = std::getenv("SAGUARO_REFILL_PARTS"); return e != nullptr && std::atoi(e) != 0; }();
    return v;
}

namespace {

int64_t pinned_share_lend_pct(const LoadState& st) {
    const strata::config::Options& o = *st.options;
    const strata::core::ModelGeometry& g = *st.g;
    strata::core::ExpertSource* const srcp = st.srcp;
    // the share of expert bytes the arena could pin (sizes the prompt path's streamed ring and its lend cap)
    if (srcp != nullptr && o.prefill_chunk > 0) {
        uint64_t pinned = 0, total = 0;
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const uint64_t b = lay.blob_bytes(l);
                total += b;
                if (srcp->pinned(l, e)) pinned += b;
            }
        double share = total ? (double) pinned / (double) total : 1.0;
        if (const char* t = std::getenv("SAGUARO_TEST_PINNED_SHARE")) share = std::atof(t);   // tests: the Windows-like ring rule
        strata::prefill::Prefill::set_pinned_share(share);
    }
    return [] {
        const char* v = std::getenv("SAGUARO_PREFILL_LEND_PCT");
        return v ? (int64_t) std::atoi(v)
                 : (int64_t) (strata::prefill::Prefill::pinned_share() >= 0.9 ? 90 : 85);
    }();
}

}  // namespace

PromptPath::PromptPath(LoadState& st)
    : ls(st), o(*st.options), g(*st.g), K(st.K), wt(*st.wt), ss(*st.ss), stages(st.stages), split_at(st.split_at),
      multi_gpu(st.multi_gpu), pf_borrow(st.pf_borrow), main_cs(st.main_cs), err(st.err), src(*st.src), srcp(st.srcp),
      xcache(*st.xcache), pool(*st.pool), peer(*st.peer), drive(*st.drive), host_res(st.host_res), d_res(st.d_res),
      kAutoLendPct(pinned_share_lend_pct(st)),
      auto_ceiling(std::max<int64_t>(8192, std::min<int64_t>(o.prefill_auto_max, o.max_context))),
      chunk_plan{
          xcache, kAutoLendPct, g, ss, srcp, src, multi_gpu, auto_ceiling,
          o.prefill_auto, o.prefill_auto_max, o.prefill_auto_cap, o.max_context, o.prefill_chunk,
          o.prefill_gfx12_16k, o.resident_cpu_experts, o.native_preset, o.pack, o.ple_gguf,
          [] { return strata::platform::mem_sample().avail_mib; },
          [](const std::string& path, std::string& why) { return strata::platform::drive_read_gbps(path, why); },
          g_last_h2d_gbps},
      prompt_pool_state{prompt_pool, pool} {
    strata::mem::chunk_ceiling(chunk_plan);
}

// #340 / SAGUARO_SPLIT_RING: a layer split's streamed-ring override, decided from the stage caches' residency.  It
// has to be in place BEFORE the split's lend regions are sized (Prefill::bytes_needed counts the ring): they were
// sized with the default ring and the override applied afterwards, so a ring of 384 borrowed 5396 slots and the RAM
// copy kept 4662 (the rest streamed from the GGUF mmap on every chunk).  Called once; later calls do nothing.
void PromptPath::decide_split_ring() {
    if (split_ring_decided || !o.serve || !multi_gpu || host_res.empty()) return;
    split_ring_decided = true;
    int64_t res_n = 0;
    for (const int32_t r : host_res) res_n += r >= 0;
    const double res_share = (double) res_n / (double) host_res.size();
    const int ring = strata::program::split_ring_slots(std::getenv("SAGUARO_SPLIT_RING"), res_share);
    if (ring > 0) {
        strata::prefill::Prefill::set_ring_override(ring);
        std::fprintf(stderr, "saguaro serve: layer split: %.0f%% of the experts resident, the prompt path's "
                             "streamed ring %d slots\n", 100.0 * res_share, ring);
    }
}

// 0.1.42 (H11): the default CPU share is armed only when the host has the memory for it.  One line says why not;
// an explicit SAGUARO_PREFILL_CPU_SHARE (other than 0) is armed anyway, with a warning when memory is short.
bool PromptPath::share_default_ok() {
    strata::prefill::share_rules::ShareMemory sm;
    strata::core::detail::HostMemory hm;
    if (strata::core::detail::host_available_memory(hm)) {
        sm.avail_ram = hm.available;
        sm.avail_commit = hm.commit == ~uint64_t{0} ? strata::prefill::share_rules::kUnknown : hm.commit;
    }
    sm.buffer_bytes = (uint64_t) (1024 + 8 * g.n_expert) * (uint64_t) g.n_embd * 4 + (256ull << 20);
    if (srcp == &src) {
        const auto& lay = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                if (xcache.slot_of(l, e) < 0 && src.resident_blob(l, e) == nullptr && !src.transient(l, e))
                    sm.inplace_bytes += (uint64_t) lay.blob_bytes(l);
    }
    const auto v = strata::prefill::share_rules::default_share_memory_verdict(sm);
    if (v.arm) return true;
    const char* ev = std::getenv("SAGUARO_PREFILL_CPU_SHARE");
    if (ev == nullptr)
        std::fprintf(stderr, "saguaro: the CPU prefill share is not armed by default: %s. SAGUARO_PREFILL_CPU_SHARE=auto "
                             "turns it on anyway\n", v.why.c_str());
    else if (std::strcmp(ev, "0") != 0)
        std::fprintf(stderr, "saguaro: WARNING SAGUARO_PREFILL_CPU_SHARE=%s is set and kept, but %s: the share can slow "
                             "prompts or fail on a machine this short of memory (SAGUARO_PREFILL_CPU_SHARE=0 turns it off)\n",
                     ev, v.why.c_str());
    return false;
}

void PromptPath::load_pipe() {
    const bool pipe_auto_stateful = ls.pipe_auto_stateful;
    const std::string& pipe_auto_path = ls.pipe_auto_path;
    const std::string& pipe_auto_layout = ls.pipe_auto_layout;
    if (pipe_auto_stateful) {
        int64_t held = xcache.slots();
        for (auto& st : stages) held += st->cache.slots();
        const int64_t all = (int64_t) g.n_layers * g.n_expert;
        const std::string vram = held >= all ? "all" : std::to_string(all > 0 ? held * 10 / all * 10 : 0) + "-" +
                                                           std::to_string(all > 0 ? held * 10 / all * 10 + 10 : 0) + " %";
        // the state's figures are read here, at the load: o.resident_budget may already be capped by the host check
        // or shrunk by the arena fallback, and o.batch by the sizing above - the key records the effective values
        char state[160];
        std::snprintf(state, sizeof state, "parallel %d, resident budget %.2f GiB, expert blob %llu B, build %s",
                      std::max(1, o.batch), (double) o.resident_budget / 1073741824.0,
                      (unsigned long long) strata::kernels::cpu::expert_layout().max_blob, SAGUARO_BUILD_STAMP);
        strata::prefill::Prefill::load_pipe_auto(pipe_auto_path, pipe_auto_layout,
                                                 std::string(state) + ", experts in VRAM " + vram, SAGUARO_BUILD_STAMP);
    }
}

// bytes -> slots for one cache: exact when it knows its per-slot offsets (a native pack's blobs differ
// per layer), otherwise max_blob each.
int64_t PromptPath::cache_slots_for(const strata::core::ExpertCache& xc, uint64_t need) const {
    return strata::program::split_lend_slots(xc.slots(), xc.bytes(), xc.slot_offsets(),
                                             (uint64_t) strata::kernels::cpu::expert_layout().max_blob, need);
}
int64_t PromptPath::part_slots(const PfPart& p, int64_t c, int64_t stage_cells, int keep) const {
    return cache_slots_for(*p.cache, strata::prefill::Prefill::bytes_needed(g, *p.ses, c, srcp != nullptr,
                                                                            stage_cells, keep));
}
uint64_t PromptPath::part_bytes(const PfPart& p, int32_t first) const {
    strata::core::ExpertCache& xc = *p.cache;
    return xc.slot_offsets() ? (uint64_t) (xc.bytes() - (int64_t) xc.slot_offsets()[first])
                             : (uint64_t) (xc.slots() - first) *
                                   (uint64_t) strata::kernels::cpu::expert_layout().max_blob;
}

int PromptPath::init_prompt_paths() {   // 0: ready; 1: failed (err set); 2: failed with "do not fit"
    for (size_t i = 0; i < stages.size(); ++i) {
        GpuStage& st = *stages[i];
        st.sp.set_stage(st.lb, i + 1 < stages.size() ? st.le : -1, i + 1 < stages.size() ? &stages[i + 1]->sp : nullptr);
        if (i + 1 < stages.size()) st.sp.set_hand_node(strata::core::numa_place_node(stages[i + 1]->dev));
        const strata::core::OnDevice on(st.dev);
        void* sb = nullptr;              // this stage's own loan, out of its own cache
        uint64_t sbb = 0;
        // `first < 0`: no loan was taken (nothing was lendable), so this stage allocates its own buffers
        if (i + 1 < pf_parts.size() && pf_parts[i + 1].first >= 0) {
            sb = st.cache.device_slot(pf_parts[i + 1].first);
            sbb = part_bytes(pf_parts[i + 1], pf_parts[i + 1].first);
        }
        if (share_pool) st.sp.set_cpu_pool(strata::sched::prompt_pool_of(prompt_pool_state, i + 1));   // one stage at a time takes a shared one (prefill.cpp)
        if (!st.sp.init(st.wt, g, st.ss, srcp, &st.cache, host_res.data(), o.prefill_chunk, (void*) st.stream,
                        err, sb, sbb)) {
            err = "layer split, CUDA" + std::to_string(st.dev) + " prompt path: " + err;
            return err.find("do not fit") != std::string::npos ? 2 : 1;
        }
    }
    if (multi_gpu) sp.set_stage(0, split_at[0], &stages[0]->sp);
    if (multi_gpu) sp.set_hand_node(strata::core::numa_place_node(stages[0]->dev));
    if (share_pool) sp.set_cpu_pool(strata::sched::prompt_pool_of(prompt_pool_state, 0));
    if (!sp.init(wt, g, ss, prefill_src, &xcache, host_res.data(), o.prefill_chunk, main_cs, err, borrow, borrow_bytes,
                 o.prefill_head_alias))
        return err.find("do not fit") != std::string::npos ? 2 : 1;
    // SAGUARO_P2P_HANDOFF=2: the prompt path's chunks too (2 buffers of a chunk in the reader's VRAM per boundary)
    if (const char* v = std::getenv("SAGUARO_P2P_HANDOFF"); v != nullptr && std::atoi(v) >= 2 && multi_gpu)
        for (size_t i = 0; i <= stages.size(); ++i) {
            const std::string line = (i == 0 ? sp : stages[i - 1]->sp).enable_peer_handoff();
            if (!line.empty()) std::fprintf(stderr, "saguaro serve: SAGUARO_P2P_HANDOFF: %s\n", line.c_str());
        }
    return 0;
}

int PromptPath::setup() {
    auto res_put = [this](int32_t* dst) -> cudaError_t {
        const cudaError_t e = cudaMemcpy(dst, host_res.data(), host_res.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        return e != cudaSuccess ? e : cudaStreamSynchronize(nullptr);
    };
    // SAGUARO_PREFILL_HELPER_SOURCE (opt-in): the prompt path may take a blob a helper's VRAM cache already
    // holds from that cache instead of reading the files again.  The helpers are idle while a prompt is read
    // (the serve path is serial: with no slots, or the single slot of --batch 1 answering, nothing else
    // decodes), so the copy needs no ordering against their kernel streams.  PLAN-solo-loop-removal step 3.
    // Everything else - the fallback's batched unbuffered reads, its pinned RAM copy, the prompt path's own
    // decisions - is forwarded unchanged.  Default off: the prompt path's source is srcp, exactly as before.
    for (int r = 0; r < drive.d.remote_count; ++r) prefill_helpers.push_back(drive.d.remote[r]);
    prefill_src = srcp;
    if (const char* hv = std::getenv("SAGUARO_PREFILL_HELPER_SOURCE"); hv != nullptr && std::atoi(hv) != 0 &&
        srcp != nullptr && !multi_gpu && stages.empty() && o.batch <= 1 && !prefill_helpers.empty()) {
        prefill_helper_src = std::make_unique<strata::core::RemotePrefillSource>(*srcp, prefill_helpers);
        prefill_src = prefill_helper_src.get();
        std::fprintf(stderr, "saguaro serve: the prompt path reads the experts a helper cache holds from that "
                             "cache (SAGUARO_PREFILL_HELPER_SOURCE)\n");
    }
    // the pool is idle while a prompt is read unless batch slots decode between its parts; with
    // SAGUARO_PREFILL_CPU_SHARE the staged-chunk limit before the chunk below sizes the loans (bytes_needed reads it)
    share_pool = o.batch <= 0 && !o.no_pool;
    bool share_has_work = strata::prefill::share_rules::default_share_has_work(
        (int64_t) xcache.slots(), (int64_t) (g.n_layers * g.n_expert));   // #1595
    if (!share_has_work)
        std::fprintf(stderr, "saguaro serve: every expert is in the GPU cache (%lld of %lld): the CPU prefill share has "
                             "nothing to take, so it is not armed by default (SAGUARO_PREFILL_CPU_SHARE=auto forces it)\n",
                     (long long) xcache.slots(), (long long) (g.n_layers * g.n_expert));
    if (share_pool && stages.empty() && !multi_gpu && share_has_work && !share_default_ok()) share_has_work = false;   // H11
    // SAGUARO_SHORT_READS: a layer split's stages take the idle pool too, for staged chunks up to 3072 tokens
    short_reads_on = short_reads::env_on(std::getenv("SAGUARO_SHORT_READS"));
    if (short_reads_on && multi_gpu) {
        int64_t held = xcache.slots();
        for (auto& st : stages) held += st->cache.slots();
        split_share = short_reads::split_share_default(
                          true, true, share_pool, std::getenv("SAGUARO_PREFILL_CPU_SHARE") != nullptr,
                          strata::prefill::share_rules::default_share_has_work(held, g.n_layers * g.n_expert), true) &&
                      share_default_ok();
        if (split_share)
            strata::prefill::Prefill::set_share_default_max(short_reads::share_max(std::getenv("SAGUARO_PREFILL_CPU_SHARE_MAX")));
    }
    // ... and beside --batch slots, per read: armed here, a read takes the pools only while no slot decodes (read_share)
    if (short_reads_on && multi_gpu && o.batch > 0 && !o.no_pool) {
        int64_t held = xcache.slots();
        for (auto& st : stages) held += st->cache.slots();
        const bool expl = std::getenv("SAGUARO_PREFILL_CPU_SHARE") != nullptr;
        rt_share = expl || (short_reads::split_share_default(
                                true, true, true, false,
                                strata::prefill::share_rules::default_share_has_work(held, g.n_layers * g.n_expert), true) &&
                            share_default_ok());
        if (rt_share) {
            if (!expl)
                strata::prefill::Prefill::set_share_default_max(short_reads::share_max(std::getenv("SAGUARO_PREFILL_CPU_SHARE_MAX")));
            strata::prefill::Prefill::arm_cpu_share(true, true);
            std::fprintf(stderr, "saguaro serve: SAGUARO_SHORT_READS beside --batch: a prompt read takes the CPU pool%s while "
                                 "no slot decodes\n", std::getenv("SAGUARO_STAGE_SERVE") ? "s (each stage its own)" : "");
        }
    }
#if !defined(SAGUARO_USE_HIP) && !defined(SAGUARO_HIP_GFX906) && !defined(SAGUARO_GPU_METAL)
    // Pascal (cc 6.x), one GPU: the default share covers staged chunks up to 3072 tokens, not 1024 (upstream
    // c4082ce8c: P100 prompt +25% at 1K, +13% at 2K, 4K+ unchanged); SAGUARO_PREFILL_CPU_SHARE_MAX still wins
    if (share_pool && stages.empty() && !multi_gpu && share_has_work) {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            strata::cc_major_of(maj) == 6)
            strata::prefill::Prefill::set_share_default_max(3072);
    }
#endif
    strata::prefill::Prefill::arm_cpu_share(share_pool,
                                            (share_pool && stages.empty() && !multi_gpu && share_has_work) || split_share);
    // ---- WHO BORROWS, AND FROM WHOSE CACHE.  One entry per prompt path: CUDA0's (layers [0, split_at[0]),
    // which is the whole model without a split) borrowing the tail of CUDA0's cache, then one per stage
    // borrowing the tail of ITS OWN cache.  A loan is sized by the exact `Prefill::bytes_needed` for the
    // chunk, is laid out by `Prefill::relayout`, and is refilled before any window reads - so outside the
    // prompt the whole cache is expert cache.  THIS IS THE POINT OF THE STRUCT: the loan used to exist only
    // for CUDA0, and `no_prefill_borrow` made every stage instead withhold a chunk-sized reserve from its
    // cache for the entire session, which is what cost the 4-way its context (see the note at the top of the
    // layer-split block).  A stage may only lend the rows for ITS OWN layers: `host_res` is one table whose
    // slot values are indices into whichever cache owns the layer, so a loan that marked rows by slot number
    // alone would hand CUDA0 a slot belonging to another stage's cache.
    // #340: a layer split whose caches already hold most experts streams few of them through the prompt path, so
    // the 384-slot ring (sized for a card that streams nearly every expert of a chunk) only makes every stage's
    // loan bigger: 96 slots (0.1.30's ring here) when >= 75% of the (layer, expert) pairs are resident.  One GPU
    // keeps the pinned-share rule.  SAGUARO_SPLIT_RING=N: N slots on a split; 0: the pinned-share rule.
    // (decided above, before the lend regions were sized: a no-op here unless the resident RAM mode skipped it)
    decide_split_ring();
    // a cache too small to lend the prompt path its buffers would make it allocate them on top - on a card
    // whose cache already filled its reserve, that is the over-subscription the auto sizing avoids - so the
    // chunk is the largest one EVERY participant can lend (a smaller chunk only reads slower)
    if (pf_borrow && d_res != nullptr) {
        pf_parts.push_back({&xcache, &ss, &sp, -1, 0, multi_gpu ? split_at[0] : g.n_layers, -1, -1, 0, {}, "", {}});
        for (auto& st : stages)
            pf_parts.push_back({&st->cache, &st->ss, &st->sp, st->dev, st->lb, st->le, -1, -1, 0, {}, "", {}});
        // The two tests plan_lend makes for CUDA0 alone, one participant at a time: a loan must leave the
        // 128-slot floor.  The percentage cap is an AUTO-chunk rule and only the auto scan applies it - an
        // explicit --prefill is the operator's number, and a loan of it only has to fit.  With one participant
        // (no split) this reduces to plan_lend exactly, so the single-GPU loan is unchanged from main.
        auto fits_one = [&](const PfPart& p, int64_t c, bool cap) -> bool {
            const int64_t k = part_slots(p, c);
            if (k <= 0 || k + 128 > p.cache->slots()) return false;
            return !(cap && k * 100 > kAutoLendPct * p.cache->slots());
        };
        // `only`: CUDA0's cache alone (#448: what one GPU would choose, for the log below); null: every one
        auto fits = [&](int64_t c, bool cap, const PfPart* only = nullptr) -> bool {
            if (only != nullptr) return fits_one(*only, c, cap);
            for (const PfPart& p : pf_parts)
                if (!fits_one(p, c, cap)) return false;
            return true;
        };
        // The chunk and the ring are one budget.  The ring used to be a fixed 384 slots taken off the top
        // before the chunk was considered: 506 MiB on a Q2_0 pack, where it was tuned, but 1,912 MiB on
        // Q8_0, more than half an 8 GB card's cache - which is what kept that card at a 1024-token chunk.
        // Size the chunk first and hand the ring what the smallest participant leaves over, up to the ring's
        // byte budget - but hand it ALL of it, as in plan_lend: the ring is the better buy per byte (the
        // measurements are there), so the chunk to take is the largest one that still leaves the ring full,
        // not the largest one that leaves it anything at all.  kRingMin is the fallback floor for a rig where
        // no chunk can afford a full ring; ring_slots() returns STAGE at or below it, which turns streaming
        // off.
        constexpr int64_t kRingMin = 16;
        // The room is a BYTE budget, as in plan_lend: a ring slot is max_blob bytes, but a cache slot holds
        // its own layer's blob, which on this rig averages 0.85 of it.  In slots the ring looked 18% cheaper
        // than it is, and a chunk whose ring only fitted after that discount was refused outright - the scan
        // stopped one step short while the chunk it did take had room to spare for the cap-sized ring.
        const int64_t kBlob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
        auto ring_room = [&](int64_t c, const PfPart* only, int64_t cap) -> int64_t {
            int64_t room = cap;
            for (const PfPart& p : pf_parts) {
                if (only != nullptr && &p != only) continue;
                // clamped at 0: a cache under 128 slots has a negative lend budget, and `slots - budget` is
                // then `slots`, which is off_[slots] - the end of the prefix sum, so that cache lends 0 bytes
                // rather than reading one entry past its offsets
                const int64_t budget = std::max<int64_t>(0, std::min(p.cache->slots() - 128,
                                                                    kAutoLendPct * p.cache->slots() / 100));
                const uint64_t avail = part_bytes(p, (int32_t) (p.cache->slots() - budget));
                const uint64_t nonring = strata::prefill::Prefill::bytes_needed_no_ring(g, *p.ses, c, srcp != nullptr);
                room = std::min(room, (int64_t) ((avail - std::min(avail, nonring)) / (uint64_t) kBlob));
            }
            return room;
        };
        // The largest chunk on the 256-token grid that `only` - or, with null, every stage - can lend with the
        // ring still at its full byte budget (ring_room is capped at ring_max, so that is room == ring_max),
        // under the operator's ceiling (auto_ceiling keeps a bare `auto` at 8192, #282).  Failing that, the
        // largest chunk whose ring clears kRingMin.
        // 0.1.39's list with its ring: the chunk it would pick, and the size up to which a prompt keeps that ring
        auto old_pick = [&](const PfPart* only) -> int64_t {
            strata::prefill::Prefill::set_ring_budget(0, 0);
            static constexpr int64_t kAutoChunks[] = {32768, 16384, 8192, 6144, 4096, 3072, 2048, 1024, 512, 256};
            for (const int64_t c : kAutoChunks) {
                if (c > 8192 && (c > o.prefill_auto_max || c > o.max_context)) continue;   // #282, as plan_lend
                if (o.prefill_auto_cap > 0 && c > o.prefill_auto_cap) continue;   // #1630
                if (fits(c, true, only)) return c;
            }
            return 0;
        };
        auto scan = [&](const PfPart* only) -> int64_t {
            if (!o.prefill_auto) {   // an explicit --prefill is the operator's number, and a loan of it only has to fit
                for (int64_t c = o.prefill_chunk; c >= 256; c /= 2)
                    if (fits(c, false, only)) return c;
                return 0;
            }
            if (!strata::prefill::Prefill::ring_bytes_enabled()) return old_pick(only);   // SAGUARO_RING_BYTES=0
            const int64_t old_chunk = old_pick(only);
            const int64_t cap = strata::prefill::Prefill::ring_cap_for(old_chunk);
            auto probe = [&](int64_t floor) -> int64_t {
                return strata::mem::biggest_chunk(auto_ceiling, [&](int64_t t) -> bool {
                    const int64_t room = ring_room(t, only, cap);
                    if (room < floor) return false;
                    strata::prefill::Prefill::set_ring_budget((int) room, 0);
                    // ring_slots() now returns `room` - unless SAGUARO_PREFILL_RING overrides it, in which
                    // case the chunk has to fit THAT ring, which is the pre-fix rule and the A/B arm
                    return fits(t, true, only);
                });
            };
            int64_t c = probe(cap);
            if (c == 0 && cap < strata::prefill::Prefill::ring_default_slots()) c = probe(kRingMin);
            return std::max(c, old_chunk);   // never a smaller chunk than 0.1.39's
        };
        int64_t chunk = scan(nullptr);
        // #448: a small card in a layer split caps every stage's chunk (an RTX 3080's 512-slot cache held a
        // 32 GB card's split to 512 tokens: prompts 6.2x slower, decode the same).  Named when it bites, so the
        // regression is one log line: each stage that cannot fund the chunk CUDA0 alone would read in.
        const int64_t alone = pf_parts.size() > 1 ? scan(&pf_parts[0]) : chunk;
        // both scans left the ring override on their own last trial: put it back on the chunk that won, which
        // is what `init` lays out and what the INFO line reports
        if (chunk > 0 && o.prefill_auto && strata::prefill::Prefill::ring_bytes_enabled()) {
            // a prompt that fits 0.1.39's chunk keeps 0.1.39's ring (one chunk: the smaller ring only slowed
            // it); the byte-budget ring is for the chunks past it
            const int64_t old_chunk = old_pick(nullptr);
            strata::prefill::Prefill::set_ring_budget(
                old_chunk >= chunk ? 0 : (int) ring_room(chunk, nullptr, strata::prefill::Prefill::ring_cap_for(old_chunk)),
                old_chunk);
        }
        // #2824: the VRAM pick, priced against the host (RAM left for the page cache, the displaced experts with no RAM
        // backup, the drive): a smaller chunk / ring when the file set the prompt re-reads outgrows the page cache.
        // The RAM copy is built by now, so its bytes and the lend slots it kept are known.
        const int64_t chunk_vram = chunk;
        if (chunk > 0 && o.prefill_auto && strata::prefill::Prefill::ring_bytes_enabled()) {
            const int64_t small0 = old_pick(nullptr);
            const int64_t cap0 = strata::prefill::Prefill::ring_cap_for(small0);
            const int64_t ring0 = small0 >= chunk ? 0 : ring_room(chunk, nullptr, cap0);
            auto restore_ring = [&] { strata::prefill::Prefill::set_ring_budget((int) ring0, small0); };
            restore_ring();
            uint64_t gc_bytes = 0;
            int64_t gc_slots = 0;
            for (const PfPart& p : pf_parts) {
                gc_bytes += (uint64_t) std::max<int64_t>(0, (int64_t) p.cache->bytes());
                gc_slots += p.cache->slots();
            }
            chunk = strata::mem::host_plan_chunk(chunk_plan,
                chunk, gc_bytes, gc_slots, [&](int64_t c) { return fits(c, true, nullptr); },
                [&](int64_t c, uint64_t& bytes, int64_t& slots) {
                    bytes = 0;
                    slots = 0;
                    for (const PfPart& p : pf_parts) {
                        const int64_t k = part_slots(p, c);
                        if (k <= 0) continue;
                        slots += k;
                        bytes += part_bytes(p, (int32_t) (p.cache->slots() - k));
                    }
                },
                [&](int64_t c) { return ring_room(c, nullptr, cap0); }, restore_ring);
        }
        // the buffers stay sized for today's chunk; the plan's smaller chunk applies to prompts longer than it (planned_chunk)
        if (chunk > 0 && chunk != chunk_vram) {
            pf_plan_chunk = chunk;
            chunk = chunk_vram;
        }
        if (chunk > 0 && alone > chunk_vram) {
            for (size_t i = 1; i < pf_parts.size(); ++i) {
                const PfPart& p = pf_parts[i];
                if (fits_one(p, alone, o.prefill_auto)) continue;
                const int dev = p.dev < 0 ? 0 : p.dev;
                cudaDeviceProp prop{};
                if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                    (void) cudaGetLastError();
                    prop.name[0] = 0;
                }
                const std::string pct =
                    o.prefill_auto ? ", and lend at most " + std::to_string(kAutoLendPct) + "%" : "";
                std::fprintf(stderr, "saguaro serve: WARNING: prompt chunk %lld tokens, not %lld: CUDA%d (%s) "
                                     "has %lld expert-cache slots, and a %lld-token chunk borrows %lld of them "
                                     "(it must keep 128%s) - prompts read slower than on CUDA0 alone (#448)\n",
                             (long long) chunk_vram, (long long) alone, dev, prop.name,
                             (long long) p.cache->slots(), (long long) alone,
                             (long long) part_slots(p, alone), pct.c_str());
                // the helper tiers start at CUDA1 without a split (and are enabled in order)
                std::fprintf(stderr, "saguaro serve:   a card this small can serve as a helper expert cache "
                                     "instead of a split stage: without --layer-split, with %s "
                                     "(docs/SECOND_GPU.md)\n",
                             dev == 1 ? "--expert-cache-device1 N" : "--expert-cache-device1..3 N, in order");
            }
        }
        if (chunk > 0) {
            if (o.prefill_auto)
                // the RESOLVED ring, not the room offered: ring_slots() clamps to [16, RING_MAX] and a chunk
                // under stream_all_min() gets STAGE, and SAGUARO_PREFILL_RING overrides both.  This is what
                // `init` lays out, and what the INFO line reports to the Monitor tab.
            {
                std::fprintf(stderr, "saguaro serve: prompt chunk auto: %lld tokens, a %lld-slot ring\n",
                             (long long) chunk,
                             (long long) strata::prefill::Prefill::ring_slots_for(chunk));
                if (strata::mem::equal_chunks())
                    std::fprintf(stderr, "saguaro serve: prompts longer than one chunk read in equal chunks, "
                                         "no short tail (SAGUARO_QFN_EVEN_CHUNKS=0: fixed chunks)\n");
                if (pf_plan_chunk > 0)
                    std::fprintf(stderr, "saguaro serve: prompts longer than %lld tokens read in equal chunks of at most %lld "
                                         "(the host-aware plan); shorter ones in one chunk\n",
                                 (long long) chunk, (long long) pf_plan_chunk);
            }
            else if (chunk != o.prefill_chunk)
                std::fprintf(stderr, "saguaro serve: prompt chunk %lld -> %lld tokens so its buffers fit in "
                                     "every expert cache\n", (long long) o.prefill_chunk, (long long) chunk);
            o.prefill_chunk = chunk;
            for (PfPart& p : pf_parts) {
                p.first = (int32_t) (p.cache->slots() - part_slots(p, chunk));
                p.first_now = p.first;
            }
            // #340: a split stage whose card still has room for the chunk's buffers (its cache already holds
            // every expert of its layers, so auto stopped short of its VRAM) keeps them as its own instead of
            // borrowing cache slots: nothing of it is lent, streamed during the prompt or refilled after it.
            // Room = the buffers + 1.5 GiB (the verify windows, the draft head, hipBLAS/cuBLAS workspaces made
            // after this).  Layer splits only - one GPU keeps its loan exactly as before.
            // SAGUARO_SPLIT_OWN_BUFFERS=0: every stage borrows (0.1.30/0.1.31).
            static const bool own_ok = [] {
                const char* v = std::getenv("SAGUARO_SPLIT_OWN_BUFFERS");
                return v == nullptr || v[0] != '0';
            }();
            if (pf_parts.size() > 1 && own_ok) {
                for (PfPart& p : pf_parts) {
                    const strata::core::OnDevice on(p.dev);
                    size_t fb = 0, tb = 0;
                    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) { (void) cudaGetLastError(); continue; }
                    const uint64_t need = strata::prefill::Prefill::bytes_needed(g, *p.ses, chunk, srcp != nullptr);
                    if ((uint64_t) fb >= need + (3ull << 29)) {
                        std::fprintf(stderr, "saguaro serve:   CUDA%d keeps its own prompt buffers (%.2f GiB of "
                                             "%.2f GiB free): no loan\n", p.dev < 0 ? 0 : p.dev,
                                     (double) need / 1073741824.0, (double) fb / 1073741824.0);
                        p.first = -1;
                        p.first_now = -1;
                    }
                }
            }
            lend_first = pf_parts[0].first;
            borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
            borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
        } else if (o.prefill_auto) {
            o.prefill_chunk = 1024;   // nothing lendable: small buffers of its own
        } else if (pf_parts.size() > 1) {
            // An explicit chunk no stage can lend in full.  main falls back to the prompt path's own buffers
            // here and so do we, rather than refusing to start - but say what every stage has, because a split
            // stage that has to allocate these on top of a cache that already filled its VRAM will not fit,
            // and `init` would otherwise report only that the buffers do not fit.
            std::fprintf(stderr, "saguaro serve: no stage can lend the prompt path its %lld-token buffers, so "
                                 "each stage allocates its own:\n", (long long) o.prefill_chunk);
            for (const PfPart& p : pf_parts)
                std::fprintf(stderr, "saguaro serve:   CUDA%d has %lld slots, and a %lld-token chunk needs "
                                     "the last %lld of them\n", p.dev < 0 ? 0 : p.dev,
                             (long long) p.cache->slots(), (long long) o.prefill_chunk,
                             (long long) part_slots(p, o.prefill_chunk));
        }
    } else if (o.prefill_auto && d_res == nullptr) {
        o.prefill_chunk = 1024;       // #85: no expert cache at all (a full 8 GB card): small buffers of its own
    }
    if (o.prefill_head_alias) {
        for (PfPart& p : pf_parts) {
            p.first = p.cache->slots() > 1 ? 1 : -1;
            p.first_now = p.first;
        }
        lend_first = pf_parts[0].first;
        borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
        borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        static constexpr int64_t candidates[] = {2048, 1536, 1024, 512};
        for (const int64_t candidate : candidates)
            if (strata::prefill::Prefill::bytes_needed(g, ss, candidate) + (512ull << 20) <=
                free_b + borrow_bytes) {
                o.prefill_chunk = candidate;
                break;
            }
        std::fprintf(stderr, "saguaro serve: prompt chunk head alias: %lld tokens with %lld MiB borrowed and "
                             "%lld MiB free\n",
                     (long long) o.prefill_chunk, (long long) (borrow_bytes >> 20), (long long) (free_b >> 20));
    }
#if defined(SAGUARO_GPU_METAL)
    // Metal: the prompt path's buffers are the Metal window's own (a region of its expert arena, metal/src/engine/window.cpp) - there is
    // no loan of expert-cache slots.  Taking one anyway made short prompts end in `Prefill::relayout` ("a chunk of at most 0": the Metal
    // Prefill has no borrowed layout) and long ones refill "lent" slots through a copy into device allocations the Metal window had given back.
    for (PfPart& p : pf_parts) { p.first = -1; p.first_now = -1; p.refill_holds.clear(); }
    lend_first = -1;
    borrow = nullptr;
    borrow_bytes = 0;
#endif
    any_loan = borrow != nullptr;
    for (size_t i = 1; i < pf_parts.size(); ++i) any_loan = any_loan || pf_parts[i].first >= 0;
    if (any_loan) {
        if (borrow != nullptr)
            std::fprintf(stderr, "saguaro serve: the prompt path borrows %lld CUDA0 cache slots (%.2f GiB)\n",
                         (long long) (xcache.slots() - lend_first), (double) borrow_bytes / 1073741824.0);
        for (size_t i = 1; i < pf_parts.size(); ++i)   // one loan per stage, from that stage's own cache
            if (pf_parts[i].first >= 0) std::fprintf(stderr, "saguaro serve:   CUDA%d prompt path borrows %lld of its %lld slots (%.2f GiB)\n",
                         pf_parts[i].dev, (long long) (pf_parts[i].cache->slots() - pf_parts[i].first),
                         (long long) pf_parts[i].cache->slots(),
                         (double) part_bytes(pf_parts[i], pf_parts[i].first) / 1073741824.0);
        // A split's RAM copy keeps the experts of the slots the prompt path borrows (the lend regions sized above):
        // every borrowed expert not kept is streamed from the GGUF mmap during every chunk.  Say both counts side
        // by side - they used to differ whenever a ring override (SAGUARO_SPLIT_RING) was set, because the regions
        // were sized with the default ring before the override applied.
        if (multi_gpu && src.complement_ready()) {
            int64_t borrowed = borrow != nullptr ? xcache.slots() - lend_first : 0;
            for (size_t i = 1; i < pf_parts.size(); ++i)
                if (pf_parts[i].first >= 0) borrowed += pf_parts[i].cache->slots() - pf_parts[i].first;
            const int64_t kept = src.resident_lent_slots();
            std::fprintf(stderr, "saguaro serve: lend sizing: the prompt path borrows %lld slots (ring %lld slots at "
                                 "chunk %lld), %lld of them keep their experts in RAM too\n",
                         (long long) borrowed,
                         (long long) strata::prefill::Prefill::ring_slots_for(o.prefill_chunk),
                         (long long) o.prefill_chunk, (long long) kept);
            if (kept < borrowed)
                std::fprintf(stderr, "saguaro serve: WARNING: %lld of the %lld borrowed slots have no RAM copy: "
                                     "their experts are streamed from the model file during every chunk\n",
                             (long long) (borrowed - kept), (long long) borrowed);
        }
    } else {
        std::fprintf(stderr, "saguaro serve: the prompt path allocates its own buffers (too few cache slots to borrow)\n");
    }
    rss_probe("the prompt path set up");
    // layer split across GPUs: a prompt path per stage, each handing its chunk's rows to the next.
    // THE CHUNK STEPS DOWN INSTEAD OF EXITING.  A split's stage caches are sized after the arena is registered, and
    // the prompt path's own buffers (no loan) are not priced into them: with the whole arena pinned (#253) a
    // `--prefill auto` split could stop at start with "device buffers for a chunk of 2048 tokens do not fit".  A
    // chunk that does not fit is tried again one size smaller, down to 512 tokens (a smaller chunk only reads slower).
    // SAGUARO_STAGE_SERVE: each stage's prompt path takes its stage's pool (set below, where the pools start)
    // P4 item 1's fifth unit (PLAN-p4-unit-5; the map's M10, R38's pool selector): the prompt_pool_of lambda
    // moved to saguaro_qfn/sched/ - the explicit state struct carries the two locals its [&] captured (the map's
    // section 4); the vector is main()'s prompt_pool above, the reference binds main()'s pool, and the struct's
    // references see every later push_back, as the capture did.
    static constexpr int64_t kStepChunks[] = {6144, 4096, 3072, 2048, 1536, 1024, 512};
    {
        // First by arithmetic: a prompt path without a loan allocates its buffers, so the chunk must leave
        // headroom on that device (a chunk that fits to the last MiB left hipBLAS nothing: its GEMMs then
        // failed to launch on gfx1201 and the prompt hung).  `bytes_needed` is the same count `init` makes.
        const int64_t kHeadroom = 512ll << 20;
        auto own_fits = [&](int64_t c, int& dev_out, int64_t& need_out, int64_t& free_out) -> bool {
            for (size_t i = 0; i <= stages.size(); ++i) {
                const bool loan = i == 0 ? borrow != nullptr : (i < pf_parts.size() && pf_parts[i].first >= 0);
                if (loan) continue;
                const int dev = i == 0 ? -1 : stages[i - 1]->dev;
                const strata::core::OnDevice on(dev);
                size_t fb = 0, tb = 0;
                cudaMemGetInfo(&fb, &tb);
                const int64_t need = (int64_t) strata::prefill::Prefill::bytes_needed(g, i == 0 ? ss : stages[i - 1]->ss, c, srcp != nullptr);
                if (need + kHeadroom > (int64_t) fb) {
                    dev_out = dev < 0 ? 0 : dev; need_out = need; free_out = (int64_t) fb;
                    return false;
                }
            }
            return true;
        };
        int dev = 0;
        int64_t need = 0, fb = 0;
        if (!own_fits(o.prefill_chunk, dev, need, fb)) {
            int64_t c = 0;
            for (const int64_t s : kStepChunks) {
                int d2 = 0;
                int64_t n2 = 0, f2 = 0;
                if (s < o.prefill_chunk && own_fits(s, d2, n2, f2)) { c = s; break; }
            }
            if (c > 0) {
                std::fprintf(stderr, "saguaro serve: a %lld-token chunk's prompt buffers need %lld MiB on CUDA%d, "
                                     "%lld MiB free: %lld-token chunks\n", (long long) o.prefill_chunk,
                             (long long) (need >> 20), dev, (long long) (fb >> 20), (long long) c);
                o.prefill_chunk = c;
            } else {
                // qfn-prompt-reserve: own_fits used to fail silently here - the card, the need and the free
                // figure were read and dropped unless a smaller chunk happened to fit.  Say why it fails.
                std::fprintf(stderr, "saguaro serve: the prompt path's own buffers do not fit: a %lld-token chunk "
                                     "needs %lld MiB on CUDA%d, %lld MiB free (the check asks for the buffers "
                                     "plus 512 MiB of headroom), and no smaller chunk fits either - that card's "
                                     "expert cache left no room for them\n", (long long) o.prefill_chunk,
                             (long long) (need >> 20), dev, (long long) (fb >> 20));
            }
        }
    }
    mem_mark("before the prompt path init");
    for (;;) {
        const int r = init_prompt_paths();
        if (r == 0) break;
        int64_t next = 0;
        for (const int64_t c : kStepChunks)
            if (c < o.prefill_chunk) { next = c; break; }
        if (r == 2 && next > 0) {
            std::fprintf(stderr, "saguaro serve: %s: trying a %lld-token chunk\n", err.c_str(), (long long) next);
            // start the prompt paths over (a failed init may hold buffers), and consume the failed allocation's
            // error: it is sticky, and the next launch check would report "out of memory" for a kernel
            for (auto& stp : stages) {
                const strata::core::OnDevice on(stp->dev);
                stp->sp.reset();
                (void) cudaGetLastError();
            }
            sp.reset();
            (void) cudaGetLastError();
            o.prefill_chunk = next;
            if (any_loan) {                  // smaller loans for the smaller chunk
                for (PfPart& p : pf_parts)
                    if (p.first >= 0) {
                        p.first = (int32_t) (p.cache->slots() - part_slots(p, next));
                        p.first_now = p.first;
                    }
                lend_first = pf_parts[0].first;
                borrow = lend_first >= 0 ? xcache.device_slot(lend_first) : nullptr;
                borrow_bytes = lend_first >= 0 ? part_bytes(pf_parts[0], lend_first) : 0;
            }
            err.clear();
            continue;
        }
        std::fprintf(stderr, "saguaro serve: %s\n", err.c_str());
        if (err.find("fit") != std::string::npos)   // #85: say what frees VRAM
            std::fprintf(stderr, "saguaro serve: the GPU has too little free VRAM for the prompt path: turn images "
                                 "off (setup: --vision no), close other programs using the GPU, use a shorter "
                                 "context, or read prompts in smaller chunks (--prefill 512)\n");
        return 1;
    }
    if (peer.valid() && o.peer_prefill_rows != 0) {
        const int64_t rows = o.peer_prefill_rows > 0 ? o.peer_prefill_rows : o.prefill_chunk * K / 2;
        if (!sp.set_peer(&peer, rows, err)) {
            std::fprintf(stderr, "saguaro serve: %s - the prompt path stays on the primary GPU\n", err.c_str());
            err.clear();
        }
    }
    // a layer split: a one-chunk prompt runs the stages one after the other, so each stage's prompt path gets the
    // next stage's GPU (the last one the first's) to stream and compute a share of its experts meanwhile
    if (multi_gpu && !stages.empty()) {
        std::vector<std::pair<strata::prefill::Prefill*, int>> paths{{&sp, 0}};
        for (const auto& st : stages) paths.emplace_back(&st->sp, st->dev);
        for (size_t i = 0; i < paths.size(); ++i) {
            const strata::core::OnDevice on(paths[i].second);
            if (!paths[i].first->set_stage_helper(paths[(i + 1) % paths.size()].first, err)) {
                std::fprintf(stderr, "saguaro serve: %s - stage %zu reads its prompts alone\n", err.c_str(), i);
                err.clear();
            }
        }
    }
    mem_mark("the head and the prompt path");
    // #340: SAGUARO_SPLIT_SMALL_OWN=S (tokens): on a layer split, every stage that borrows keeps the slots for an
    // S-token chunk's buffers for the whole session (0.1.29's own buffers, carved from the tail of its cache):
    // a request of at most S prompt tokens then lends, streams and refills nothing, a longer one lends (and
    // refills) only the slots above them.  Their experts stay non-resident (the CPU / PCIe path computes them).
    // SAGUARO_SPLIT_SMALL_MAX=M: a request of at most M prompt tokens reads in S-token chunks on those stages
    // (several chunks, still nothing lent) instead of borrowing for a bigger one.
    if (multi_gpu && !pf_parts.empty() && !host_res.empty()) {
        const char* v = std::getenv("SAGUARO_SPLIT_SMALL_OWN");
        const int64_t S = v ? strata::mem::request_chunk(std::atoll(v), o.prefill_chunk) : 0;
        const char* vm = std::getenv("SAGUARO_SPLIT_SMALL_MAX");
        split_small = S;
        split_small_max = S > 0 ? std::max<int64_t>(S, vm ? std::atoll(vm) : S) : 0;
        int64_t evicted = 0;
        for (PfPart& p : pf_parts) {
            if (S <= 0 || p.first < 0) continue;
            const int32_t first_s = std::max<int32_t>(p.first, (int32_t) (p.cache->slots() - part_slots(p, S)));
            int64_t n = 0;
            for (int64_t l = p.lb; l < p.le; ++l)
                for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                    int32_t& r = host_res[(size_t) (l * g.n_expert + ex)];
                    if (r >= first_s) { r = strata::core::kNotResident; ++n; }
                }
            evicted += n;
            std::fprintf(stderr, "saguaro serve:   CUDA%d keeps %lld slots for %lld-token prompts (%lld experts "
                                 "no longer resident)\n", p.dev < 0 ? 0 : p.dev,
                         (long long) (p.cache->slots() - first_s), (long long) S, (long long) n);
        }
        if (evicted > 0) {
            if (d_res != nullptr)
                res_put(d_res);
            for (auto& st : stages) {
                const strata::core::OnDevice on(st->dev);
                res_put(st->d_res);
            }
        }
    }
    for (PfPart& p : pf_parts)
        if (p.first >= 0) p.gname = "CUDA" + std::to_string(p.dev < 0 ? 0 : p.dev) + " prompt loan";
    return 0;
}

void PromptPath::tr(const char* what, long long a, long long b) const {
    if (!trace) return;
    std::fprintf(stderr, "saguaro trace: %s %lld %lld\n", what, a, b);
    std::fflush(stderr);
}

// Every participant gives its loan back here: the rows it lent are refilled into the SAME slots from
// the arena, the residency table is restored, and one upload puts it on every device.  A stage refills
// through its own cache and its own device - a slot refilled into the wrong cache would leave that
// stage's cache holding an expert it does not own, which is silent and produces plausible tokens.
// (split in two halves so a layer split can queue every stage's copies before it waits for any: #340)
// SAGUARO_REFILL_PARTS=1 (gfx1151's table): a lent slot of a GGUF read in place is refilled from the pieces in the mapping.
// The default assembles the blob in a staging buffer first (a 4 MB copy on this thread), then copies that.
bool PromptPath::refill_issue(PfPart& p, std::string& e) {
    tr("refill start", (long long) p.lent.size());
    const strata::core::OnDevice on(p.dev);
    p.sp->kv_keep_invalidate();   // the loan's slots are about to hold experts: the kept prefixes in them are gone
    for (const auto& [i, slot] : p.lent) {   // D-4: queued, one wait (SAGUARO_REFILL_BLOCKING=1: each)
        strata::core::BlobPart parts[3];
        const int np = refill_parts() && !refill_blocking() ? srcp->blob_parts(i / g.n_expert, i % g.n_expert, parts) : 0;
        if (np > 0) {   // the GGUF read in place: the tensors' pieces go from the mapping to the slot, no assembled copy
            if (!p.cache->fill_slot_queued_parts(slot, parts, np, e)) return false;
            host_res[(size_t) i] = slot;
            continue;
        }
        // PLAN-relief-fence-fix-142: the hold is taken BEFORE the latch and kept until this part's
        // sync_queued has landed the copy (refill_wait).  The blocking knob copies on this thread, but a
        // relief on ANOTHER thread (a K/V grow's give-way: layer.cpp:1361/1739/1878) can still flip the
        // offsets and discard under that memcpy, so both shapes are held.
        p.refill_holds.push_back(srcp->mark_reads_async());
        const uint8_t* b = srcp->blob_stable(i / g.n_expert, i % g.n_expert);
        const int64_t nb = (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(i / g.n_expert);
        if (b == nullptr || !(refill_blocking() ? p.cache->fill_slot_blocking(slot, b, e, nb)
                                                : p.cache->fill_slot_queued(slot, b, e, nb)))
            return false;
        if (!refill_blocking()) srcp->note_async_read(b, nullptr);   // #1237
        host_res[(size_t) i] = slot;
    }
    return true;
}
bool PromptPath::refill_wait(PfPart& p, std::string& e) {
    const strata::core::OnDevice on(p.dev);
    if (!p.cache->sync_queued(e)) return false;
    p.refill_holds.clear();   // this part's queued copies have landed: its holds release now
#if defined(_WIN32)
    // The copies have landed: the file pages touched by the loan need not stay in the working set.
    for (const auto& [i, slot] : p.lent)
        srcp->release(i / g.n_expert, i % g.n_expert);
#endif
    p.lent.clear();
    p.lent_chunk = 0;
    return true;
}
bool PromptPath::refill_one(PfPart& p, std::string& e) {
    p.sp->room.returned();
    if (p.lent.empty()) return true;
    return refill_issue(p, e) && refill_wait(p, e);
}
// #340: with several stages every stage's copies go out first (each card on its own link), then each is
// waited for - the same copies into the same slots, so the same cache; one stage: refill_one exactly.
// SAGUARO_REFILL_SERIAL=1: stage after stage, as 0.1.30/0.1.31.
static const bool refill_serial = std::getenv("SAGUARO_REFILL_SERIAL") != nullptr;
bool PromptPath::refill(std::string& e) {
    const auto t_rf = Clock::now();
    int64_t n_lent = 0, n_parts = 0;
    for (PfPart& p : pf_parts) p.sp->room.returned();
    for (PfPart& p : pf_parts)
        if (!p.lent.empty()) { n_lent += (int64_t) p.lent.size(); ++n_parts; }
    if (n_parts > 1 && !refill_serial) {
        for (PfPart& p : pf_parts)
            if (!p.lent.empty() && !refill_issue(p, e)) return false;
        for (PfPart& p : pf_parts)
            if (!p.lent.empty() && !refill_wait(p, e)) return false;
    } else {
        for (PfPart& p : pf_parts)
            if (!p.lent.empty() && !refill_one(p, e)) return false;
    }
    if (n_parts > 0 && res_upload) res_upload();
    if (trace && n_parts > 0) {
        std::fprintf(stderr, "saguaro trace: refilled %lld slots on %lld stage(s) in %.1f ms\n",
                     (long long) n_lent, (long long) n_parts,
                     std::chrono::duration<double, std::milli>(Clock::now() - t_rf).count());
        std::fflush(stderr);
    }
    return true;
}
// lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
// rounded up to 256), laid out in the last of the slots it may borrow - per participant, out of that
// participant's own cache, and marking only that participant's own layers
int64_t PromptPath::lend_want(int64_t tokens) const {
    // what this segment needs, capped by the configured chunk: a request lends only what its own
    // prompt needs, so a large chunk costs a short prompt nothing
    const int64_t want_full = strata::mem::planned_chunk(tokens, o.prefill_chunk, pf_plan_chunk);
    // #340: a short enough request reads in the stages' own S-token chunks (nothing lent)
    return o.prefill_head_alias ? o.prefill_chunk
         : split_small > 0 && tokens <= split_small_max ? std::min(want_full, split_small) : want_full;
}
// a participant's K/V staging covers reads reaching `reach` cells (0: the whole context; nothing staged: always).
// P124q (mangonel, 11-28): `rses` - the session this read RUNS ON: beside the slots the prompt path reads into
// the slot's own SessionState, and the loan is sized from what THAT conversation is backed for.  Sizing it from
// `p.ses` (the main context, what the part was built with) let a continued conversation's next turn keep a loan
// that was laid out while the MAIN session's backing was the one that mattered - and prefill's gate, which
// checks the slot's session, refused the chunk (163840 held, 165888 reached) and the engine went with it.
bool PromptPath::stage_covers(const PfPart& p, int64_t reach, const strata::core::SessionState* rses) const {
    const strata::core::SessionState& ses = rses != nullptr ? *rses : *p.ses;
    const int64_t have = p.sp->stage_cells();
    if (have <= 0) return true;
    // P124e (round 8, manager card): an elastic conversation's loan is sized from what it is BACKED for
    // (a loan whose staging reaches cells that are only addressed, not mapped, is a fault waiting).
    const int64_t need = strata::prefill::Prefill::stage_cells_elastic(ses, reach,
                                                                       strata::core::session_backed_cells(ses));
    return strata::core::stage_loan_covers(have, need, ses.qsa_states[ses.qsa_primary()].max_cells);
}
// `reach`: the furthest cell the reads on this loan go to (0: any - the K/V staging covers the whole context)
// `rses` (P124q): the read's session per participant (index = pf_parts index), null entries: the main one
bool PromptPath::lend(int64_t tokens, std::string& e, int64_t exact, int64_t reach,
                      const std::vector<const strata::core::SessionState*>* rses) {
    seg_lend = 0;
    const bool give_on = (bool) loan_floor;
    if (pf_parts.empty()) return true;                     // its own buffers: nothing to lend
    const auto t_ln = Clock::now();
    if (land_refills && !land_refills(e)) return false;
    // #879: an adaptive round's swaps still pending (a solo request's last round, applied only at its next
    // window) target slots the loan may cover; unlanded they are not lent, the prompt path's buffers overwrite
    // them, and applying them later makes those buffers resident experts.  They land first.
    std::vector<std::pair<int32_t, int32_t>> pend0;
    if (land_swaps) pend0 = land_swaps();
    const int64_t want_seg = lend_want(tokens);
    // `exact`: a planned segment read on - the loan it was read with (what is left would size another)
    const int64_t want = exact > 0 ? std::min(exact, o.prefill_chunk) : want_seg;
    if (want <= 0) {
        e = "prefill: cannot lend buffers for an empty request segment";
        return false;
    }
    bool any = false;
    for (size_t ki = 0; ki < pf_parts.size(); ++ki) {
        PfPart& p = pf_parts[ki];
        if (p.first < 0) continue;
        // P124q: the session this read runs on (the slot's own state beside the slots), for the sizing below
        const strata::core::SessionState* rses_k =
            rses != nullptr && ki < rses->size() ? (*rses)[ki] : nullptr;
        // P124e (round 8, manager card): the staging is sized from the ELASTIC STATE (backed cells + the
        // one step the read's grow runs ahead), not from a whole-context reach: what cannot be backed
        // must not be staged, and a smaller region is a smaller loan (the cache keeps the slots).
        const int64_t cells = o.prefill_head_alias
                                  ? 0
                                  : strata::prefill::Prefill::stage_cells_elastic(
                                        rses_k != nullptr ? *rses_k : *p.ses, reach,
                                        strata::core::session_backed_cells(rses_k != nullptr ? *rses_k
                                                                                             : *p.ses));
        if (!p.lent.empty()) {
            // its current loan already covers this - as judged against the session the read runs on (P124q)
            if (want <= p.lent_chunk && stage_covers(p, reach, rses_k)) continue;
            // ONLY this participant's loan goes back: `refill` would return the other participants'
            // loans too, and their buffers are still laid out in their caches - marking those slots
            // resident again would hand the next window a prompt buffer in place of an expert
            if (!refill_one(p, e)) return false;
        }
        const strata::core::OnDevice on(p.dev);
        int64_t want_p = want;
        int32_t first = p.first_now;
        // read-prefix keep (kv_prefix_keep.hpp): a loan that holds one staging region per QSA layer lets
        // a read copy only the blocks that are new; when this cache cannot lend such a region, the loan
        // is laid out as before (one shared pool, whole prefix restaged per layer and chunk).
        int keep_p = 0;
        if (cells > 0 && strata::prefill::Prefill::kv_keep_wanted()) {
            const int64_t nk = part_slots(p, want, cells, 1);
            const int64_t room_k = give_on ? p.cache->slots() - loan_floor(p.cache) : p.cache->slots();
            if (nk > 0 && nk + 128 <= p.cache->slots() && (!give_on || nk <= room_k)) keep_p = 1;
        }
        // --prefill-head-alias: the loan laid out at start (slot 1 on) is kept; a hybrid layout cannot relayout
        if (!o.prefill_head_alias) {
            // #2090: the loan a chunk needs is NOT monotonic in the chunk: a chunk above the scan's small_max
            // lays out the byte-budget ring (199 slots at 5120), one at or below it 0.1.39's (384 at 4096), so
            // a request's smaller chunk can need MORE slots than the auto chunk's region (p.first) holds.  The
            // loan starts where the chunk itself needs it (the 128-slot floor aside); a chunk that cannot be
            // lent even then is halved until it can, instead of ending the engine.
            int64_t need_p = part_slots(p, want_p, cells, keep_p);
            // SAGUARO_ELASTIC_SLOTS_GIVE: a loan stays above the slots the cache may give the batch slots
            const int64_t room_p = give_on ? p.cache->slots() - loan_floor(p.cache) : p.cache->slots();
            while ((need_p <= 0 || need_p + 128 > p.cache->slots() || (give_on && need_p > room_p)) && want_p > 256) {
                want_p = std::max<int64_t>(256, want_p / 2 / 256 * 256);
                need_p = part_slots(p, want_p, cells, keep_p);
            }
            if (need_p <= 0 || need_p + 128 > p.cache->slots() || (give_on && need_p > room_p)) {
                e = "prefill: no chunk of this request fits the slots that can be lent (#2090)";
                return false;
            }
            if (want_p != want)
                std::fprintf(stderr, "saguaro serve: prompt chunk %lld -> %lld tokens for this request: its "
                             "buffers do not fit the slots that can be lent (#2090)\n", (long long) want,
                             (long long) want_p);
            if (need_p > p.cache->slots() - p.first)   // the case that ended the engine before (#2090)
                std::fprintf(stderr, "saguaro serve: the loan for a chunk of %lld tokens (%lld slots) is larger than the "
                             "auto chunk's (%lld slots): starting it earlier (#2090)\n", (long long) want_p,
                             (long long) need_p, (long long) (p.cache->slots() - p.first));
            first = (int32_t) (p.cache->slots() - need_p);
        }
        if (want_p != p.sp->chunk() || first != p.first_now ||
            (!o.prefill_head_alias && !stage_covers(p, reach, rses_k))) {
            // SAGUARO_DEBUG_SLOT_GUARD: the relaid loan must not reach a slot another part loans on this
            // cache or a chunk either give-way handed out - the loan's region is the one the round-10
            // card suspects the give-ways of crossing with (round 10 update 2's lead, from one line).
            if (strata::core::slot_give_guard_on()) {
                std::vector<strata::core::GiveLoan> ls;
                for (const PfPart& q : pf_parts)
                    if (&q != &p && q.cache == p.cache && q.first_now >= 0)
                        ls.push_back({q.cache, q.gname.c_str(), q.first_now, q.cache->slots()});
                const std::string what = "CUDA" + std::to_string(p.dev < 0 ? 0 : p.dev) +
                                         " lays the prompt buffers down again";
                int64_t cl = -1, ch = -1;
                if (p.cache->vmm_range() != nullptr && p.cache->vmm_range()->granularity() != 0) {
                    const uint64_t gG = p.cache->vmm_range()->granularity();
                    cl = (int64_t) (p.cache->slot_offset(first) / gG);
                    ch = (int64_t) ((p.cache->slot_offset(p.cache->slots()) + gG - 1) / gG);
                }
                strata::core::slot_give_guard(p.cache, {"loan relayout", what.c_str(), first,
                                                        p.cache->slots(), cl, ch}, ls,
                                              guard_regions ? guard_regions(p.cache)
                                                            : std::vector<strata::core::GiveRegion>{});
            }
            const int64_t had = p.sp->stage_cells();
            if (!p.sp->relayout(want_p, p.cache->device_slot(first), part_bytes(p, first), e, cells,
                                keep_p)) return false;
            if (p.sp->stage_cells() != had && p.sp->stage_cells() > 0)
                std::fprintf(stderr, "saguaro serve: CUDA%d: the prompt path's K/V staging holds %lld cells (a loan of "
                             "%lld slots, chunk %lld)\n", p.dev < 0 ? 0 : p.dev, (long long) p.sp->stage_cells(),
                             (long long) (p.cache->slots() - first), (long long) want_p);
            p.first_now = first;
        }
        if (!pend0.empty()) {
            int64_t n_in = 0, n_all = 0;
            for (const auto& [i, sl] : pend0)
                if (i / g.n_expert >= p.lb && i / g.n_expert < p.le) { ++n_all; n_in += sl >= first ? 1 : 0; }
            if (n_all > 0)
                std::fprintf(stderr, "saguaro serve: CUDA%d: a loan from slot %d met %lld adaptive swap(s) still pending, "
                                     "%lld into the loan's slots (%s)\n", p.dev < 0 ? 0 : p.dev, (int) first,
                             (long long) n_all, (long long) n_in, lands_swaps ? "landed first" : "NOT landed: SAGUARO_LEND_LAND_PENDING=0");
        }
        for (int64_t l = p.lb; l < p.le; ++l)              // THIS participant's layers only
            for (int64_t ex = 0; ex < g.n_expert; ++ex) {
                const size_t i = (size_t) (l * g.n_expert + ex);
                if (host_res[i] >= first) {
                    p.lent.emplace_back((int32_t) i, host_res[i]);
                    host_res[i] = strata::core::kNotResident;
                    any = true;
                }
            }
        p.lent_chunk = want_p;
        p.sp->room.lent();
    }
    for (const PfPart& p : pf_parts)
        if (p.first >= 0) seg_lend = std::max(seg_lend, p.lent_chunk);
    if (any && res_upload) res_upload();
    if (trace) {
        int64_t n_lent = 0;
        for (const PfPart& p : pf_parts) n_lent += (int64_t) p.lent.size();
        std::fprintf(stderr, "saguaro trace: lent %lld slots for %lld tokens in %.1f ms\n", (long long) n_lent,
                     (long long) want, std::chrono::duration<double, std::milli>(Clock::now() - t_ln).count());
        std::fflush(stderr);
    }
    return true;
}

}  // namespace saguaro::model::qfn
