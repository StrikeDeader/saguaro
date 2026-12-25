// include/saguaro_qfn/obs/batch_stats.hpp - the batch stat lines that lived in generate.cpp's main()
// (P4 split's M3, PLAN-p4-qfn-obs step 3; the map's R52 telemetry half - "bdone_stats, bdone_say,
// batch_stat_line, report_batch_window", section 5.E's R52 row and wave 1's M3 row: "the telemetry/stat
// lines; leaves").  Moved from engines/qfn/src/program/generate.cpp; generate.cpp includes this, builds the
// state where the lambdas were, and the forwarding lambdas keep every call site verbatim.
//
// What moved, in the region's order: bdone_stats (the BDONE tail), bdone_say (the per-answer completion line
// + the host RAM ledger), the Monitor's STAT line comment + the window's bstat_* state + bstat_reset and
// batch_stat_line (the STAT line), and report_batch_window (the BSTAT line).  The moved lambdas captured
// main()'s locals by [&]; the explicit state struct below is what the move carries (the unit-5/6/7/12/15/19
// pattern): every reference binds the same main() local the capture had, seeing every later write, as the
// capture did.  Two mechanisms the region forces, both established:
//   - BSlot (R51) and GpuStage (R17) are generate.cpp's main-local / anonymous-namespace types, so the state
//     is templated on the element types and the three line functions are header-inline templates: the bodies
//     instantiate in generate.cpp's TU - the one that can name them (unit 15's shape);
//   - the two generate.cpp-local readers the bodies call (turbo_take - the slot-turbo counters, and promo_now
//     - the adaptive tier's promoted experts) ride in the struct as std::function members, one indirection
//     later (the unit-7/15 pattern).  promo_now's own lambda stays in generate.cpp (the state carries it).
// report_batch_window is NOT templated and carries no state: its two inputs (the SAGUARO_BATCH_TELEMETRY
// gate and the BatchWindowSampler) are declared after the seat and are read outside the moved four (the
// stage_in_flight wiring), so they stay in generate.cpp and ride the call as parameters - the forwarding
// lambda passes them.  The bstat_* window state becomes the struct's members; bstat_reset becomes reset(),
// which the seat calls once where the declarations stood (the declarations' initializers are independent
// pure reads - the cache counters, the file-tier read count, the promo pick, the clock - so the reset's
// order changes no value).  The bt_* window-timing state between batch_stat_line and report_batch_window,
// the SAGUARO_BATCH_TELEMETRY read and the sampler stay in generate.cpp (the serve loop's, not the lines').
//
// NOT a CPU-only header, and the second GPU-adjacent one in saguaro_qfn/obs/: bdone_stats's turbo line reads the
// slot-turbo counters through turbo_take, whose generate.cpp body is device-side (cudaMemcpyDeviceToHost /
// cudaMemsetAsync) - but the call rides the std::function, so this header carries no CUDA name of its own.
// The only TU that includes this is generate.cpp's, which every build that compiles it has the
// CUDA-compatible runtime and the tree's include paths (strata/config/options.hpp reaches
// strata/core/settings_file.hpp, whose JSON reader strata_fmt/sf_json.h lives in the top tree's src/ - the
// same crossing M1's M2 catches named; the strata target and the metal arm both carry it).  strata_obs's
// archive itself gains no source (unit 9's CMake note stands): the state + the four functions are all
// inline here.
#pragma once

#include "saguaro_qfn/config/options.hpp"           // strata::config::Options (the STAT line's expert_cache_remote / mmap_experts reads)
#include "saguaro_qfn/core/batch_telemetry.hpp"     // strata::core::BatchWindowSampler (report_batch_window's sampler)
#include "saguaro_qfn/core/conversation_buffer.hpp" // strata::core::parked_block_pool_held (bdone_say's RAM ledger)
#include "saguaro_qfn/core/conversation_cache.hpp"  // strata::core::ConversationCache (bdone_say's RAM ledger)
#include "saguaro_qfn/core/conversation_memory.hpp" // strata::core::available_host_bytes (bdone_say's RAM ledger)
#include "saguaro_qfn/core/expert_cache.hpp"        // strata::core::ExpertCache (xcache + the stages' caches)
#include "saguaro_qfn/core/expert_source.hpp"       // strata::core::ExpertDispatch / ExpertSource / FileExpertSource (drive.d, src, srcp)
#include "saguaro_qfn/core/geometry.hpp"            // strata::core::ModelGeometry (g)
#include "saguaro_qfn/core/idle_host_ram.hpp"       // strata::core::turn_captures / heap_free_bytes (bdone_say's RAM ledger)
#include "saguaro_qfn/core/layer.hpp"               // strata::core::qsa_kv_host_bytes (bdone_say's RAM ledger)
#include "saguaro_qfn/core/remote_experts.hpp"      // strata::core::RemoteExperts (remote_experts)
#include "saguaro_qfn/core/session.hpp"             // strata::core::SessionState / session_slot_backed (bslot_ss, the STAT line)
#include "saguaro_qfn/core/session_dir.hpp"         // strata::core::SessionDir (sdir)
#include "saguaro_qfn/kernels/cpu/expert_layout.hpp" // strata::kernels::cpu::expert_layout (the STAT line's all_bytes)
#include "saguaro_qfn/kernels/ngram.hpp"            // strata::kernels::PleTable (ple_table)
#include "saguaro_qfn/platform/protocol_out.hpp"    // strata::platform::protocol_printf (the STAT + BSTAT lines)
#include "saguaro_qfn/program/tier_stats.hpp"       // strata::program::StatTiers / stat_tiers / stat_vram_hit (the STAT line)
#include "saguaro_qfn/program/turbo_skip.hpp"       // strata::program::turbo_skip::bar_label (bdone_stats's turbo line)
#include "saguaro_qfn/program/vram_live.hpp"        // strata::program::vram_report_s (the STAT line's gate)
#include "saguaro_qfn/turbo/registry.hpp"           // strata::turbo::turbo_drop_of / turbo_skip_of (bdone_stats's turbo line)

#include <algorithm>   // std::max (the STAT line's clamps)
#include <array>       // std::array (remote_experts, vl_slot_backed)
#include <atomic>      // std::atomic / std::memory_order (vl_slot_backed)
#include <chrono>      // std::chrono::steady_clock (Clock)
#include <cstddef>     // size_t (the loops)
#include <cstdint>     // int64_t / uint64_t (the counters)
#include <cstdio>      // std::fprintf / stderr / std::snprintf / std::fopen / std::fgets / std::sscanf / std::fclose (the lines + the RAM ledger)
#include <functional>  // std::function (turbo_take, promo_now)
#include <memory>      // std::unique_ptr / std::shared_ptr (stages, sdir, bslot_ss)
#include <string>      // std::string (bdone_stats's return)
#include <vector>      // std::vector (bs, stages, bslot_ss)

namespace strata::obs {

// batch_stall.hpp declares the same alias in this namespace (generate.cpp keeps its own `using Clock` for
// the rest of the file); the moved bodies' Clock:: reads stay verbatim, so the alias is here too - the same
// type, redeclared, which the standard allows.
using Clock = std::chrono::steady_clock;

/// The explicit state for the moved batch stat lines: the seat's references + callables (the [&] captures
/// became these) and the STAT line's window state (the bstat_* locals the lambda kept).  Built in main()
/// where the lambdas were; the references bind the same locals the captures had, seeing every later write,
/// as the capture did.
template <class BSlotT, class GpuStageT>
struct BatchStatsState {
    const std::vector<BSlotT>& bs;                            ///< the batch slots (bdone_stats / bdone_say read them)
    const strata::core::ExpertDispatch& d;                    ///< drive.d: the engine-wide cache counters
    std::function<void(int, unsigned long long*)> turbo_take; ///< the slot-turbo counters' reader (the request's own)
    std::function<int64_t()> promo_now;                       ///< ajob ? a_swapped : adapt_nswaps (the promoted experts)
    strata::core::ExpertCache& xcache;                        ///< the primary card's expert cache
    const std::vector<std::unique_ptr<GpuStageT>>& stages;    ///< the per-GPU stages (their caches fold into the STAT line)
    const std::array<strata::core::RemoteExperts, 3>& remote_experts; ///< the remote cards' expert caches
    const strata::config::Options& o;                         ///< the options (the STAT line's reads)
    const strata::core::ModelGeometry& g;                     ///< the loaded shape (the STAT line's all_experts)
    const strata::core::FileExpertSource& src;                ///< the expert source (the STAT line's tier figures)
    strata::core::ExpertSource* const& srcp;                  ///< the active source's pointer (bdone_say's RAM tier; null: none)
    strata::core::ConversationCache& conversations;           ///< the conversation cache (bdone_say's RAM ledger)
    const std::shared_ptr<strata::core::SessionDir>& sdir;    ///< the session folder (bdone_say's RAM ledger; null until the serve loop wires it)
    strata::kernels::PleTable& ple_table;                     ///< the PLE table (bdone_say's RAM ledger)
    const std::vector<std::vector<std::unique_ptr<strata::core::SessionState>>>& bslot_ss; ///< the slot sessions (the STAT line's backed walk)
    std::array<std::atomic<uint64_t>, 64>& vl_slot_backed;    ///< g_vl_slot_backed (VramLive's beat thread reads these)
    std::function<uint64_t()> main_ckpt_bytes;                ///< the main chain's checkpoints + the spare ones (bdone_say's RAM ledger)
    // the STAT line's window state (the bstat_* locals the lambda kept)
    int64_t toks = 0, off = 0, acc = 0;
    int64_t hits0 = 0, toks0 = 0, off0 = 0, acc0 = 0;
    int64_t look0 = 0, promo0 = 0;
    int64_t files0 = 0;   // P125s: the file tier's reads, for the STAT line's disk=
    Clock::time_point t1 = Clock::now();

    /// The moved bstat_reset: the window restarts at now, over the counters as they stand.
    void reset() {
        t1 = Clock::now();
        hits0 = d.cache_hits;
        look0 = d.cache_hits + d.cache_admitted + d.cache_refused;
        promo0 = promo_now();
        files0 = src.file_reads();
        toks0 = toks; off0 = off; acc0 = acc;
    }
};

// the tail every BDONE carries: " <hits> <lookups> <drafts accepted> <drafts offered>" - the slot's own
// figures (the engine-wide cache counters since its request started, as the solo DONE reports them)
template <class BSlotT, class GpuStageT>
std::string bdone_stats(BatchStatsState<BSlotT, GpuStageT>& stats, int b) {
    const BSlotT& sl = stats.bs[(size_t) b];
    char t[128];
    std::snprintf(t, sizeof t, " %lld %lld %lld %lld",
                  (long long) (stats.d.cache_hits - sl.cache0),
                  (long long) (stats.d.cache_hits + stats.d.cache_admitted + stats.d.cache_refused - sl.look0),
                  (long long) sl.draft_acc, (long long) sl.draft_off);
    // PLAN-turbo-live: one line per request with skip or drop on, on its BDONE (like the solo request's)
    {
        const int d = strata::turbo::turbo_drop_of(sl.turbo), s = strata::turbo::turbo_skip_of(sl.turbo);
        if (d != 0 || s != 0) {
            unsigned long long c3[3];
            stats.turbo_take(b + 1, c3);
            std::fprintf(stderr, "saguaro batch: slot %d: turbo drop=%d skip=%s: %llu picks, %llu dropped, "
                                 "%llu skipped\n", b, d, strata::program::turbo_skip::bar_label(s),
                         c3[0], c3[1], c3[2]);
        }
    }
    return std::string(t);
}

// ui-drafts-kept2: one per-answer completion line for a batch slot - the solo path's "saguaro serve:" line's
// batch counterpart, written where the slot's BDONE goes out: what the answer generated, its decode ms and
// tok/s, and the drafts its windows kept of those offered ("drafts accepted A of O"), so a log can compare
// drafting before/after a change.  The BDONE line itself is unchanged (the server reads it); a slot that
// generated no token has no decode to compare and gets no line.
template <class BSlotT, class GpuStageT>
void bdone_say(BatchStatsState<BSlotT, GpuStageT>& stats, int b, const char* fin, double ms) {
    const BSlotT& sl = stats.bs[(size_t) b];
    if (sl.produced <= 0) return;
    std::fprintf(stderr, "saguaro batch: slot %d's answer done (%s): %lld generated in %.1f ms (%.1f tok/s), "
                         "drafts accepted %lld of %lld\n",
                 b, fin, (long long) sl.produced, ms, ms > 0 ? 1000.0 * (double) sl.produced / ms : 0.0,
                 (long long) sl.draft_acc, (long long) sl.draft_off);
    // paul-oom-140b6 round 2: the host RAM ledger at every answer's end - what the process holds anonymously
    // (/proc/self/status RssAnon) against the holders the engine names; "other" is what no holder explains
    // (the Paul gate of 12-18 lost ~34 KiB a cell there and no line said where)
    if (FILE* f = std::fopen("/proc/self/status", "r")) {
        char ln[256];
        unsigned long long anon_kib = 0, swap_kib = 0;   // (a swapped page leaves RssAnon: count VmSwap too)
        while (std::fgets(ln, sizeof ln, f) != nullptr)
            if (std::sscanf(ln, "RssAnon: %llu kB", &anon_kib) != 1 &&
                std::sscanf(ln, "VmSwap: %llu kB", &swap_kib) == 1) break;
        std::fclose(f);
        const uint64_t tier_b = stats.srcp != nullptr ? stats.srcp->resident_ram_bytes() : 0;
        const uint64_t anon = (uint64_t) (anon_kib + swap_kib) << 10, kv = strata::core::qsa_kv_host_bytes();
        const uint64_t pool = strata::core::parked_block_pool_held(), cache = stats.conversations.bytes();
        // paul-oom-followups item 3: the run-3 "other" column's holders, named - the session folder's
        // write-behind turn saves (the captured SessionLogTurn images queued for its writer: a whole
        // capture holds the conversation's whole K/V once more plus the running state, until it lands;
        // pending_bytes is the folder's own count of them) and the PLE row cache's resident rows (Direct
        // mode only - the mmap mode's rows are the file cache, not anonymous RAM)
        const uint64_t saves = stats.sdir != nullptr ? stats.sdir->pending_bytes() : 0;
        const uint64_t ple = (uint64_t) stats.ple_table.row_cache_rows() * stats.ple_table.row_bytes();
        // the turn captures held for a park, the live checkpoints (the slots' whose vectors no read owns now,
        // the main chain's, the spare ones), and what glibc has free but keeps
        const uint64_t holds = strata::core::turn_captures().bytes();
        const uint64_t ahead = stats.sdir != nullptr ? stats.sdir->pre_read_bytes() : 0;
        uint64_t cks = stats.main_ckpt_bytes();
        for (const BSlotT& s : stats.bs)
            if (!s.reading)
                for (const auto& c : s.checks) cks += c.bytes();
        const uint64_t heap = strata::core::heap_free_bytes();
        const uint64_t named = kv + tier_b + pool + cache + saves + ple + holds + ahead + cks + heap;
        const auto avail = strata::core::available_host_bytes();
        if (anon_kib > 0)
            std::fprintf(stderr, "saguaro batch: host RAM ledger: %.2f GiB anonymous: the K/V copies %.2f, the "
                                 "expert RAM tier %.2f, the park pool %.2f, the conversation cache %.2f, the "
                                 "turn saves %.2f, the PLE rows %.2f, the held captures %.2f, the "
                                 "untaken pre-reads %.2f, the "
                                 "checkpoints %.2f, the freed heap %.2f, other "
                                 "%.2f GiB; %.2f GiB available, slot %d at %zu tokens; "
                                 "VmSwap %.2f GiB (in the total)\n",
                         (double) anon / 1073741824.0, (double) kv / 1073741824.0, (double) tier_b / 1073741824.0,
                         (double) pool / 1073741824.0, (double) cache / 1073741824.0,
                         (double) saves / 1073741824.0, (double) ple / 1073741824.0,
                         (double) holds / 1073741824.0, (double) ahead / 1073741824.0,
                         (double) cks / 1073741824.0, (double) heap / 1073741824.0,
                         (double) (anon > named ? anon - named : 0) / 1073741824.0,
                         avail ? (double) *avail / 1073741824.0 : -1.0, b, sl.ids.size(),
                         (double) swap_kib / 1048576.0);
    }
}

// the Monitor's STAT line while the batch windows run (the same format the maya engines print and the server's
// tiers parser reads): at most once a second, over what was decoded since the last line - the engine-wide
// expert-cache hits / lookups and the MTP drafts the windows offered and kept
// the experts the adaptive VRAM tier has promoted into VRAM since the engine started: the asynchronous tier's
// `a_swapped` when --adapt-async runs, else the blocking tier's `adapt_nswaps` (the same pick the decode timing
// line makes at dt_sw0).  promo= in the STAT line reports how many landed since its last line, per token.
template <class BSlotT, class GpuStageT>
void batch_stat_line(BatchStatsState<BSlotT, GpuStageT>& stats, int active_slots) {
    if (strata::program::vram_report_s() > 0) {   // (VramLive OFF: nothing reads these atomics, walk nothing)
        for (size_t k = 0; k < stats.bslot_ss.size() && k < stats.vl_slot_backed.size(); ++k) {   // (serve thread: VramLive reads these)
            uint64_t b = 0;
            for (const auto& u : stats.bslot_ss[k]) b += strata::core::session_slot_backed(*u);
            stats.vl_slot_backed[k].store(b, std::memory_order_relaxed);
        }
    }
    const Clock::time_point now = Clock::now();
    const double el = std::chrono::duration<double>(now - stats.t1).count();
    if (el < 1.0) return;
    const int64_t h = stats.d.cache_hits - stats.hits0;
    const int64_t look = stats.d.cache_hits + stats.d.cache_admitted + stats.d.cache_refused - stats.look0;
    const double n = (double) std::max<int64_t>(1, stats.toks - stats.toks0);
    // PLAN-qfn-per-request-read-stats (parity 14): what the page's qwen tier layout reads beside the hit
    // share - ram_fetch: the routed selections a token found outside the VRAM caches, and the residency
    // the bar draws (tierShares() in serve/web/server.js): the experts in the VRAM caches, in the RAM
    // tier and on the file tier, with the caches' slots and bytes as they stand NOW (the adaptive tier
    // moves them).  P125s: the RAM tier is what the resident copy (the --resident-budget-gib complement)
    // actually holds and the SSD tier is the rest of the files - a rig with 11 GiB of RAM and 72 GiB of
    // experts says so; without a copy the tier outside the caches is RAM as before (the mmap's page
    // cache, or the resident arena).  disk= counts this window's file-tier reads per token, the way the
    // DS4 engine reports its storage reads.
    int64_t v_used = stats.xcache.resident(), v_slots = (int64_t) stats.xcache.slots();
    double v_bytes = (double) stats.xcache.bytes();
    for (const auto& st : stats.stages) {
        v_used += st->cache.resident();
        v_slots += (int64_t) st->cache.slots();
        v_bytes += (double) st->cache.bytes();
    }
    for (int r = 0; r < 3; ++r)
        if (stats.o.expert_cache_remote[(size_t) r] > 0) {
            v_used += stats.remote_experts[(size_t) r].resident();
            v_slots += stats.remote_experts[(size_t) r].resident();   // (as the INFO line counts their slots)
            v_bytes += stats.remote_experts[(size_t) r].gib() * 1073741824.0;
        }
    const int64_t all_experts = (int64_t) stats.g.n_layers * (int64_t) stats.g.n_expert;
    // P125s: the experts the resident copy holds NOW (count and bytes from ONE locked pass, after
    // relief's trims and the adaptive tier's exchanges, so the two cannot straddle a trim);
    // 0 without one, which is plain mmap or arena mode.
    int64_t comp_used = 0;
    uint64_t comp_bytes = 0;
    stats.src.resident_expert_stats(comp_used, comp_bytes);
    // the file tier's bytes where there is one (the mapped source), the arena's where there is not
    const double all_bytes = (double) (comp_used > 0 || stats.o.mmap_experts
                                           ? stats.src.expert_bytes()
                                           : strata::kernels::cpu::expert_layout().total);
    const strata::program::StatTiers tiers =
        strata::program::stat_tiers(all_experts, all_bytes, v_used, v_bytes,
                                    comp_used, (double) comp_bytes, stats.o.mmap_experts);
    const double vhit = strata::program::stat_vram_hit(h, look, v_used, all_experts);
    char vhit_s[32] = "";
    if (vhit >= 0.0) std::snprintf(vhit_s, sizeof vhit_s, "vram_hit=%.4f ", vhit);
    strata::platform::protocol_printf("STAT tok_s=%.2f ms_tok=%.2f %sram_fetch=%.3f disk=%.3f promo=%.3f "
                "vram_used=%lld vram_slots=%lld ram_used=%lld ram_gb=%.1f vram_gb=%.1f disk_gb=%.1f "
                "draft_acc=%lld draft_off=%lld active=%d\n",
                n / std::max(1e-9, el), 1000.0 * el / n, vhit_s,
                (double) std::max<int64_t>(0, look - h) / n,
                (double) std::max<int64_t>(0, stats.src.file_reads() - stats.files0) / n,
                (double) std::max<int64_t>(0, stats.promo_now() - stats.promo0) / n,
                (long long) v_used, (long long) v_slots,
                (long long) tiers.ram_used, tiers.ram_gb, v_bytes / 1073741824.0, tiers.disk_gb,
                (long long) (stats.acc - stats.acc0), (long long) (stats.off - stats.off0), active_slots);
    stats.reset();
}

/// The BSTAT window line (the map's R52 telemetry half's fourth line): the batch windows' sampler's output,
/// one line per complete window.  The moved lambda's two inputs ride the call as parameters (the
/// SAGUARO_BATCH_TELEMETRY gate and the sampler are declared after the seat and read outside the moved
/// four - the stage_in_flight wiring - so they stay in generate.cpp); the body is the moved one.
inline void report_batch_window(bool telemetry_enabled, strata::core::BatchWindowSampler& telemetry,
                                int processed_rows, int active_rows, bool idle, Clock::time_point started) {
    if (!telemetry_enabled) return;
    const auto sample = telemetry.complete(processed_rows, active_rows, idle, started, Clock::now());
    if (!sample) return;
    strata::platform::protocol_printf("BSTAT %lld %lld %lld %lld\n", (long long) sample->windows,
                (long long) sample->processed_rows, (long long) sample->active_rows,
                (long long) sample->elapsed_ms);
}

}  // namespace strata::obs