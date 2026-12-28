// models/qfn/qfn_resident.cpp - see qfn_resident.hpp.
#include "qfn_resident.hpp"

#include "saguaro_qfn/core/conversation_memory.hpp"
#include "saguaro_qfn/core/host_grow_room.hpp"
#include "saguaro_qfn/core/on_device.hpp"
#include "saguaro_qfn/core/pin_budget.hpp"
#include "saguaro_qfn/core/resident_policy.hpp"
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp"
#include "saguaro_qfn/prefill/prefill.hpp"
#include "saguaro_qfn/program/split_ring.hpp"
#include "saguaro_qfn/program/split_rules.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>

namespace saguaro::model::qfn {

ResidentRam::ResidentRam(saguaro::model::qfn::LoadState& ls, strata::mem::ChunkPlanState& cp)
    : o(*ls.options), g(*ls.g), src(*ls.src), arena_src(*ls.arena_src), srcp(ls.srcp), xcache(*ls.xcache), stages(ls.stages),
      multi_gpu(ls.multi_gpu), host_res(ls.host_res), d_res(ls.d_res), peer(*ls.peer), remote_opt(ls.remote_opt),
      remote_experts(*ls.remote_experts), ss(*ls.ss), split_at(ls.split_at), profile(ls.profile), profile_all(ls.profile_all),
      ple_table(*ls.ple_table), pf_borrow(ls.pf_borrow), kv_host_one_conv(ls.kv_host_one_conv), err(ls.err), chunk_plan(cp),
      auto_ceiling(cp.auto_ceiling), kAutoLendPct(cp.kAutoLendPct) {}

// ---- the resident RAM mode (--resident-experts / --resident-cpu-experts): the experts the GPU cache does not
// hold are copied from experts.bin into RAM once, so no decode or prompt step reads the file (the plain mmap
// mode reads them through the OS file cache, which a small-RAM PC keeps giving back to the SSD).  Built here,
// after the prompt path's lend plan is known: the slots it may lend (the cache's last ones) have their experts
// streamed during a prompt and copied back after it, so those are kept in RAM too as far as RAM allows.  The
// bytes are the file's bytes and the placement is the same, so the answers are the plain mmap mode's; the
// share-of-pinned figure above (which sizes the prompt path) is left as the mmap mode's for the same reason.
// --adapt-async (opt-in): where the asynchronous adaptive tier does not apply, the blocking tier runs, said once.
// It exchanges experts between the GPU caches and the resident RAM copy only (the copy is checked once it is
// built, below).  Beside the --batch slots it advances between their windows, never between a prompt's chunks;
// not with --batch-groups (pipelined slot groups), a peer tier or the helper GPUs' tier, which pick their swaps
// from the same table.  The pipelined decode loop (--pipeline-windows 2) has windows in flight at every tick:
// there the steps that overwrite something a window may still read wait for those windows (see adapt_tick);
// SAGUARO_PIPELINE_ADAPT_ASYNC=0 keeps the blocking tier beside it instead.
int ResidentRam::build() {
    auto adapt_async_off = [&](const char* why) {
        std::fprintf(stderr, "saguaro generate: --adapt-async 1 is off (%s): the blocking adaptive tier\n", why);
        o.adapt_async = 0;
    };
    if (o.adapt_async) {
        static const bool pl_async = [] {
            const char* v = std::getenv("SAGUARO_PIPELINE_ADAPT_ASYNC");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const char* why = !o.serve ? "it needs --serve"
                        : o.adapt_every <= 0 || o.adapt_swaps <= 0 ? "the adaptive tier is off"
                        : !o.resident_cpu_experts && srcp != &arena_src ? "it needs the resident RAM mode, --resident-experts, or the expert arena"
                        : multi_gpu && srcp == &arena_src ? "not with a layer split in the arena mode"
                        : o.pipeline_windows >= 2 && srcp == &arena_src ? "not with --pipeline-windows 2 in the arena mode"
                        : o.batch > 0 && o.batch_groups > 1 ? "not with --batch-groups (the pipelined slot groups)"
                        : peer.valid() ? "not with --peer-device"
                        : remote_opt ? "not with --remote-expert-opt"
                        : o.pipeline_windows >= 2 && !pl_async ? "not with --pipeline-windows 2 (SAGUARO_PIPELINE_ADAPT_ASYNC=0)"
                        : nullptr;
        if (why != nullptr) adapt_async_off(why);
    }
    if (o.resident_cpu_experts) {
        int64_t lend_from = -1;
        if (o.prefill_chunk > 0 && !o.no_prefill_borrow && d_res != nullptr && xcache.slots() > 0) {
            int64_t chunk = o.prefill_chunk;
            const int64_t k = strata::mem::plan_lend(chunk_plan, chunk);
            if (k > 0) lend_from = xcache.slots() - k;
        }
        // a layer split: the experts every later stage's cache holds are left out of the RAM copy, as CUDA0's are
        // (with them the copy keeps no lend region: pin_cache_complement turns the loan off)
        // (true of the single lend region only: the stage_lend_regions block below hands every part's
        // borrowed tail to the copy as well, so under a split the copy keeps a lend region per part again)
        std::vector<std::pair<int32_t, int32_t>> stage_pairs;
        for (auto& st : stages)
            for (int64_t l = st->lb; l < st->le; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (st->cache.slot_of(l, e) >= 0) stage_pairs.emplace_back((int32_t) l, (int32_t) e);
        // A helper GPU's experts are left out of the RAM copy as a stage's are - the RAM
        // that duplication would take goes to colder experts instead.
        for (int r = 0; r < 3; ++r) {
            if (o.expert_cache_remote[(size_t) r] <= 0) continue;
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    if (remote_experts[(size_t) r].holds(l, (int32_t) e)) stage_pairs.emplace_back((int32_t) l, (int32_t) e);
        }
        // The split's lend regions.  The serve scan lends the tail slots of EVERY part's cache - CUDA0's own
        // part first, then every stage (the `pf_parts` loop below) - and `lend_from` above is switched off in
        // pin_cache_complement the moment `additional_gpu_pairs` is non-empty, so until now none of those experts
        // were in the RAM copy: during a prompt they came back through page faults from the mapped files.
        // Measured 2026-10-06 on an RTX 2000 Ada + 5060 Ti rig (17/48 split, IQ3_S mapped from the GGUF,
        // --prefill auto, one 73K-token prompt): 3.7 GiB read from the NVMe for the one prompt (the arena
        // mode reads 1.1 GiB), and one 8192-token chunk spent 1.5 s of its 3.9 s on host staging (arena:
        // 0.37 s).  Size each part's region at the largest chunk the scan can ever pick - auto's ceiling, or an
        // explicit --prefill, which the scan only walks down - take its tail slots with the scan's own
        // arithmetic, and list the pairs from the highest slot down, as the borrowing takes them.  #340 is
        // honoured the same way (the same free-VRAM test, at this startup moment): a part whose card can
        // fund the bound chunk's buffers outright lends nothing at any pick, so it gets no region and no RAM
        // is spent on it.  The single-GPU loan is untouched: without a split the lend region stays in
        // pin_cache_complement's own path, and no regions are set.
        std::vector<std::vector<std::pair<int32_t, int32_t>>> stage_lends;
        decide_split_ring();   // the ring the prompt path really uses, BEFORE bytes_needed sizes the regions below
        if (pf_borrow && d_res != nullptr && o.prefill_chunk > 0 && multi_gpu && !stages.empty()) {
            const int64_t bound = o.prefill_auto ? auto_ceiling : o.prefill_chunk;
            static const bool own_ok = [] {
                const char* v = std::getenv("SAGUARO_SPLIT_OWN_BUFFERS");
                return v == nullptr || v[0] != '0';
            }();
            for (size_t i = 0; i <= stages.size(); ++i) {   // the scan's part order: CUDA0, then every stage
                strata::core::ExpertCache& xc = i == 0 ? xcache : stages[i - 1]->cache;
                const strata::core::SessionState& ses = i == 0 ? ss : stages[i - 1]->ss;
                const int64_t dev = i == 0 ? -1 : stages[i - 1]->dev;
                const int64_t lb = i == 0 ? 0 : stages[i - 1]->lb;
                const int64_t le = i == 0 ? split_at[0] : stages[i - 1]->le;
                if (xc.slots() <= 0 || le <= lb) continue;
                const uint64_t need = strata::prefill::Prefill::bytes_needed(g, ses, bound);
                if (own_ok) {   // the card funds its buffers at any chunk the scan can pick: nothing is lent
                    const strata::core::OnDevice on(dev);
                    size_t fb = 0, tb = 0;
                    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess) {
                        if ((uint64_t) fb >= need + (3ull << 29)) continue;
                    } else (void) cudaGetLastError();
                }
                // its tail slots, as the scan's `cache_slots_for` counts them
                int64_t k = strata::program::split_lend_slots(
                    xc.slots(), xc.bytes(), xc.slot_offsets(),
                    (uint64_t) strata::kernels::cpu::expert_layout().max_blob, need);
                k = std::min(k, xc.slots() - 128);                       // the scan's 128-slot floor
                if (o.prefill_auto) k = std::min(k, kAutoLendPct * xc.slots() / 100);   // the auto cap
                if (k <= 0) continue;
                std::vector<std::pair<int32_t, int32_t>> region;
                for (int64_t l = lb; l < le; ++l)
                    for (int64_t e = 0; e < g.n_expert; ++e)
                        if (xc.slot_of(l, e) >= xc.slots() - k) region.emplace_back((int32_t) l, (int32_t) e);
                std::sort(region.begin(), region.end(),
                          [&](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) {
                              return xc.slot_of(a.first, a.second) > xc.slot_of(b.first, b.second);
                          });
                if (!region.empty()) stage_lends.push_back(std::move(region));
            }
            src.stage_lend_regions(std::move(stage_lends));
        }
        {   // the pack's and the MTP head's files: read at start, their cache is given back by the complement's drop
            std::vector<std::string> drop;
            for (const std::string& d : {o.pack, o.mtp}) {
                std::error_code ec;
                if (d.empty()) continue;
                if (std::filesystem::is_regular_file(d, ec)) { drop.push_back(d); continue; }
                for (const auto& f : std::filesystem::directory_iterator(d, ec))
                    if (f.is_regular_file(ec)) drop.push_back(f.path().string());
            }
            src.set_extra_drop_files(std::move(drop));
        }
        const std::vector<std::pair<int32_t, int32_t>>& rank_all = profile_all.empty() ? profile : profile_all;
#if defined(__linux__)
        // P124e: with the K/V host copy elastic, a GPU-registered page cannot be given back (relieve_ram skips the
        // registered prefix), so a complement registered WHOLE leaves a growing conversation no RAM but swap (mortar:
        // the 546K read stalled at 90 %).  Register only the hottest share and leave the rest as a releasable,
        // page-locked tail.  paul-oom-140b6: the share is what the box has left BESIDE the K/V copies grown to
        // --max-context and D-019's host reserve (host_grow::tier_register_cap) - the old max(budget/2, budget - ctx x
        // 15.4 KiB - 2 GiB) registered half the budget whatever the K/V needed: Paul's 4.0 of 8.0 GiB, so its 5.69 GiB
        // tier could give only 1.69 GiB and every later grow logged "gave 0.00 GiB back" into the OOM kill.  0 is a
        // real answer: nothing registered, every tier byte can give way, its GPU copies go through the CPU (slower).
        // Defaults only: a value the operator set wins.
        if (o.serve && o.resident_pin && o.resident_budget > 0) {
            const char* he = std::getenv("SAGUARO_KV_HOST_ELASTIC");
            if (he == nullptr || std::atoi(he) != 0) {
                const double gib = (double) o.resident_budget / 1073741824.0;
                const auto rd = strata::core::sample_host_memory();
                const uint64_t reserved = strata::core::qsa_kv_host_reserved_bytes();
                const uint64_t backed = strata::core::qsa_kv_host_bytes();
                // (round 2: + one turn's host image of the conversation at the whole context - the guarantee's term)
                const uint64_t growth = (reserved > backed ? reserved - backed : 0) + kv_host_one_conv;
                const uint64_t reserve = rd ? strata::core::host_grow::reserve_bytes(rd->limit) : 0;
                const uint64_t cap = strata::core::host_grow::tier_register_cap(
                        (uint64_t) o.resident_budget, rd ? std::optional<uint64_t>(rd->available) : std::nullopt,
                        growth, reserve);
                char v[32];
                std::snprintf(v, sizeof v, "%.2f", (double) cap / 1073741824.0);
                setenv("SAGUARO_PIN_GUARD", "2", 0);
                setenv("SAGUARO_PARTIAL_PIN", "1", 0);
                setenv("SAGUARO_PARTIAL_PIN_GIB", v, 0);
                std::fprintf(stderr, "saguaro generate: elastic K/V host copy: the expert RAM tier registers its hottest %s "
                                     "of %.1f GiB for the GPU: %.2f GiB of RAM available less the K/V copies' growth to "
                                     "--max-context %lld with one turn's image (%.2f GiB) and the host reserve (%.2f GiB, D-019); the rest can "
                                     "give way to the growing conversations (SAGUARO_PARTIAL_PIN_GIB sets it)%s\n",
                             std::getenv("SAGUARO_PARTIAL_PIN_GIB"), gib, rd ? (double) rd->available / 1073741824.0 : 0.0,
                             (long long) o.max_context, (double) growth / 1073741824.0, (double) reserve / 1073741824.0,
                             cap == 0 && rd ? " - nothing registered: the tier's GPU copies go through the CPU (slower, "
                                              "D-054), every byte of it can give way" : "");
            }
        }
#endif
        // bl30: the host-RAM plan's wants beside the tier's (host_ram_plan.hpp - the plan itself is made once
        // inside pin_cache_complement): the PLE row cache as it was opened (--ple-row-cache rows of the
        // geometry's row bytes), the conversation cache when it is explicit (the auto pool sizes itself from
        // the RAM free at serve start - the park block below - so the load-time plan counts it as nothing),
        // and the pinned extras' pin reserve (the same figures pin_budget.hpp holds: Windows CUDA 640 soft +
        // its quarter as hard, at least 64; Linux holds none, and the staging / hand-off buffers size
        // themselves at first use).
        // PLAN-ple-auto-oom2: the PLE table's own bytes when the table is IN RAM (the --ple-io ram mode, or
        // auto's choice): ram mode carries no row cache - the table itself is the PLE consumer's RAM - so the
        // plan counts the table, not the cache, and keeps the sum of PLE-in-RAM + the tier + the room under the
        // machine's available RAM by cutting from the bottom of the order: context first, the caches give way
        // (the memory rule).  The decision above already counted the tier beside the table; whichever runs
        // first, the sum stays under available.  Direct keeps the row cache's want, as before.
        // PLAN-ple-locked-double-count: count the table ONLY when its bytes are NOT already out of the pin-time
        // reading - an UNLOCKED Mmap table.  A LOCKED table (mlock OK, ram mode mlocks the mapping) has its pages
        // unevictable, so MemAvailable - what pin_cache_complement re-reads - already excludes them; counting them
        // as a want again double-counts and prints an over-committed "cut the PLE row cache" line on a machine
        // with room (the review's LOW-1; the tier cut cannot fire there - the ple want absorbs the overage).  The
        // table's own locked() flag says which; a locked table keeps the row cache's want, as Direct does.
        strata::core::hostram::Wants ram_others;
        ram_others.ple = ple_table.is_open() && ple_table.mode() == strata::kernels::PleIo::Mmap && !ple_table.locked()
                             ? ple_table.rows() * (uint64_t) ple_table.row_bytes()
                             : (uint64_t) std::max<int64_t>(o.ple_row_cache, 0) * (uint64_t) strata::kernels::PLE_ROW_BYTES;
        ram_others.conversation = o.conversation_cache_mib > 0 ? ((uint64_t) o.conversation_cache_mib << 20) : 0;
        {
            const uint64_t soft_mib = strata::core::pin_detail::soft_reserve_default_mib();
            ram_others.pinned =
                soft_mib == 0 ? 0 : (soft_mib + (soft_mib / 4 > 64 ? soft_mib / 4 : 64)) << 20;
        }
        // PLAN-qfn-ram-tier-overcommit: the K/V the host copies commit - what the tier's DEFAULT sizing (no
        // --resident-budget-gib: the what-fits clamp, the no-budget whole-complement check) yields its room to,
        // the PLE room rule turned around.  The same figure the PLE decision above counts.
        const uint64_t kv_committed = strata::core::resident::committed_kv_bytes(
            strata::core::qsa_kv_host_bytes(), strata::core::qsa_kv_host_step_bytes());
        bool resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, stage_pairs, lend_from,
                                                    o.resident_headroom, o.resident_budget, &rank_all, &ram_others,
                                                    kv_committed);
        std::string whole_err;
        if (!resident_ok && o.resident_soft) {
            // #467: the whole complement does not fit - keep what does, the hottest by the profile, through the #403
            // budget path (sized by available memory) instead of none: the misses outside it read the same file bytes
            // the mmap fallback reads, so the answers are unchanged.  Nothing pinned: the old fallback below.
            whole_err = err;
            resident_ok = src.pin_cache_complement(xcache, err, o.resident_pin, stage_pairs, -1, o.resident_headroom,
                                                   strata::core::FileExpertSource::kResidentWhatFits, &rank_all,
                                                   nullptr, kv_committed);
            if (resident_ok)
                std::fprintf(stderr, "saguaro generate: WARNING: the whole resident RAM mode does not fit (%s); %.2f "
                                     "GiB of the experts the GPU does not hold, the hottest by the expert profile, are "
                                     "kept in RAM and the rest are read from the model folder through the OS file "
                                     "cache\n",
                             whole_err.c_str(), (double) src.resident_bytes() / 1073741824.0);
            else
                err = whole_err + "; " + err;
        }
        // the startup reads are done: the view of experts.bin back, the file tier as chosen above
        bool startup_kept = false;
        if (src.startup_unbuffered()) {
            std::string why;
            const auto end_t0 = std::chrono::steady_clock::now();
            startup_kept = !src.end_startup_unbuffered(why);
            if (startup_kept) std::fprintf(stderr, "saguaro generate: WARNING: %s\n", why.c_str());
            else
                std::fprintf(stderr, "saguaro generate: the startup reads are done: experts.bin mapped again (%.0f ms)\n",
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - end_t0).count());
        }
        // #669 / #765: a big chunk lends many cache slots to the prompt path, and each lent slot's expert is read back
        // from the SSD whenever the RAM could not keep its copy (31 GB: auto:32768 read prompts ~3x slower than auto).
        // Said, never capped: --prefill is the user's, and with the RAM for them it is the faster one (+21-35%).
        // #1683: with a RAM budget the lend region is kept after the ranked experts, as far as the budget reaches, so
        // the advice there is a larger budget, not a smaller chunk (the budget used to keep none of it whatever the chunk)
        if (resident_ok && lend_from >= 0 && (o.prefill_chunk > 8192 || o.resident_budget > 0) && xcache.slots() > lend_from &&
            src.resident_lent_slots() < xcache.slots() - lend_from)
            std::fprintf(stderr, "saguaro generate: WARNING: a prompt chunk of %lld tokens lends %lld cache slots to the "
                                 "prompt path, but only %lld of their experts fit in RAM: the others are read from the "
                                 "SSD on every chunk, and prompts can read ~3x slower than with --prefill auto (#669). "
                                 "%s keeps them all in RAM\n",
                         (long long) o.prefill_chunk, (long long) (xcache.slots() - lend_from),
                         (long long) src.resident_lent_slots(),
                         o.resident_budget > 0 ? "A larger --resident-budget-gib (the lend region comes after the ranked experts), or a smaller --prefill,"
                                               : "A smaller --prefill, or auto,");
        if (resident_ok) {
            // --adapt-async: twice the exchange buffers - the second half bounces the copies in whose source is not
            // page-locked (an asynchronous copy instead of the driver's staged, synchronous one)
            if (o.adapt_async && !src.reserve_exchanges(2 * std::min<int64_t>(o.adapt_swaps, 96), err,
                                                        std::min<int64_t>(o.adapt_swaps, 96)))
                adapt_async_off(err.c_str());
            // pageable buffers would make every copy of a round synchronous (the driver stages them): that is the
            // blocking tier's cost, so the asynchronous tier is not worth running - said, and the blocking tier stays
            if (o.adapt_async && !src.exchange_pinned())
                adapt_async_off("the exchange buffers could not be page-locked");
            if (o.adapt_every > 0 && o.adapt_swaps > 0 &&
                !src.reserve_exchanges(std::min<int64_t>(o.adapt_swaps, 96), err)) {
                std::fprintf(stderr, "saguaro generate: CPU expert residency: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "saguaro generate: resident RAM mode: %.2f GiB of experts in RAM (%s), %lld in the GPU "
                                 "cache; adaptive swaps %s\n",
                         (double) src.resident_bytes() / 1073741824.0,
                         src.complement_pinned() ? "page-locked" : src.locked_bytes() > 0 ? "locked" : "pageable",
                         (long long) xcache.resident(),
                         o.adapt_every > 0 && o.adapt_swaps > 0 ? "exchange them with the GPU cache (no file reads)"
                                                                : "off");
        } else if (o.resident_soft) {
            std::fprintf(stderr, "saguaro generate: WARNING: the resident RAM mode does not fit (%s); the experts the "
                                 "GPU does not hold are read from the model folder through the OS file cache "
                                 "(--mmap-experts), which is slower when the RAM cannot keep them\n", err.c_str());
        } else if (o.resident_budget > 0) {
            // #403: a RAM budget that cannot be kept is not a reason to stop - the experts it would have held are
            // read from the files like the ones outside it (pin_cache_complement leaves nothing half-built)
            std::fprintf(stderr, "saguaro generate: WARNING: the RAM budget (--resident-budget-gib) cannot be kept (%s); "
                                 "every expert the GPU does not hold is read from the model files %s "
                                 "(--mmap-experts), which is slower\n", err.c_str(),
                         src.unbuffered() ? "with unbuffered I/O" : "through the OS file cache");
        } else {
            std::fprintf(stderr, "saguaro generate: CPU expert residency: %s\n", err.c_str());
            return 1;
        }
        // #577: the unbuffered choice above was made before the RAM copy existed, from the budget asked for; now the
        // copy is built, decide again from the RAM it really holds and the expert bytes outside it (on a 96 GB PC
        // the file cache keeps those, and every refill after a prompt read the drive instead).  Windows and Linux: the
        // unbuffered reads exist there
#if defined(_WIN32) || defined(__linux__)
        if (o.mmap_experts && o.resident_budget > 0 && !startup_kept) {
            std::string why;
            const bool was = src.unbuffered();
            const bool ub = src.recheck_unbuffered(why);
            std::fprintf(stderr, "saguaro generate: the file tier reads %s%s (%s)\n",
                         ub ? "unbuffered" : "through the file cache", ub == was ? "" : " (changed)", why.c_str());
            // MODEL-UPDATE round 2 (opt-in SAGUARO_PROMPT_DIRECT=1): the prompt path's batched reads unbuffered while
            // decode keeps the file cache (z440, UD-Q4_K_XL, 39 GiB budget: all-unbuffered doubled the 6K prompt but
            // cost decode 9-13%).  The same bytes either way.
            if (!ub && [] { const char* v = std::getenv("SAGUARO_PROMPT_DIRECT"); return v != nullptr && v[0] == '1'; }()) {
                std::string pw;
                const bool pd = src.open_prompt_direct(pw);
                std::fprintf(stderr, "saguaro generate: the prompt path's expert reads %s\n",
                             pd ? "go unbuffered (SAGUARO_PROMPT_DIRECT=1)" : ("stay buffered: " + pw).c_str());
            }
        }
#endif
    }
    // (the arena mode has no RAM copy to exchange with: its experts are always in RAM, the tier only copies them in)
    if (o.adapt_async && !src.complement_ready() && srcp != &arena_src) adapt_async_off("the resident RAM mode is not running");
    // pp-opt: with the file tier unbuffered, the mapped view of experts.bin is only a fallback from here on - and while
    // it exists NTFS serves the unbuffered reads one at a time (drop_mapping).  SAGUARO_KEEP_MAPPING=1 keeps it (A/B).
    if (srcp == &src && src.unbuffered() && std::getenv("SAGUARO_KEEP_MAPPING") == nullptr) {
        std::string why;
        const bool dropped = src.drop_mapping(why);
        std::fprintf(stderr, "saguaro generate: the mapped view of the experts %s (%s)\n",
                     dropped ? "is closed" : "stays open", why.c_str());
        // --ple-io mmap / ram maps the PLE shard for the whole run; when that shard also holds experts, NTFS still runs
        // the unbuffered reads of that one file one at a time (--ple-io direct keeps no mapping).  The resolved mode
        // is what counts: --ple-io auto's choice (ple_auto.hpp) may have landed on a mapped read.
        if (dropped && src.gguf_mode() && !o.ple_gguf.empty() && ple_table.mode() == strata::kernels::PleIo::Mmap) {
            // (review N4: the resolved mode is what counts - under --ple-io auto the flag's value is "auto" while
            //  the table reads mapped because the rule resolved ram; the provisional open under auto is Direct,
            //  so the condition above can only hold there for a resolved ram)
            const char* io_what = o.ple_io != "auto" ? o.ple_io.c_str() : "auto (resolved to ram)";
            std::fprintf(stderr, "saguaro generate: note: --ple-io %s keeps %s mapped; if that shard holds experts, their "
                                 "reads stay serialized (--ple-io direct keeps no mapping)\n",
                         io_what, o.ple_gguf.c_str());
        }
    }
    return 0;
}

}  // namespace saguaro::model::qfn
