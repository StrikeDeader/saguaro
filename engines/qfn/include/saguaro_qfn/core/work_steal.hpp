// include/saguaro_qfn/core/work_steal.hpp - decode's work stealing: the routed experts of a verify window that a stage
// card with nothing to do computes for the stage that has (SAGUARO_DECODE_WORK_STEAL, opt-in; header-only: the
// decisions are arithmetic, no GPU).
//
// The survey's situation (PLAN-x5): while several chats decode on a layer split, one card often waits while another
// computes its experts. The waiting card would take some of the busy card's expert rows - from its own VRAM cache,
// or by reading the blob from the resident RAM copy - and write the rows into the busy card's mapped host rows
// (returned over PCIe), exactly like the shipped cross-card tiers: a helper computes with the SAME kernels as the
// primary's hit path (q8_1 activations + the grouped expert kernel) from the same activation values, so an expert
// gives bit-identical rows on either card (peer_experts.hpp), and RemoteExperts already writes helper rows into the
// same pinned, portable, mapped host memory the primary sums from (remote_experts.hpp).
//
// What already lends a card today: --expert-cache-device1..3 (RemoteExperts: a card that runs NO stage computes the
// experts its cache holds), --remote-expert-opt (a probed share of the misses onto such a helper - measured on a
// 2x RX 6900 XT rig: a window whose helper-held experts were streamed over the primary's link instead cost 59 ms
// against 34 ms, remote_expert_opt / expert_pool_dispatch_multi), and --peer-device (a second card as an adaptive
// tier for a one-card primary). None of those covers the fleet rig, because there EVERY card runs a stage: the
// 4x Tesla T4 QFN machine splits its 48 layers into four ranges, and a stage's cache fills from its OWN range's
// ranked pairs only ("A STAGE'S FILL DEPENDS ONLY ON ITS OWN RANGE AND ITS OWN FREE VRAM", generate.cpp). So a
// waiting stage card holds no blob of its neighbour's layers: the cross-stage warm hit is ~0, and anything else it
// could compute arrives as a blob copy from the RAM arena.
//
// What the live numbers say (docs/media/monitor-4xT4.svg, the fleet rig decoding with 8 chats, README 12-03): GPU
// load 75 % mean of the 4 cards; PCIe 60/225/48/451 MB/s on Gen3 x16 (~11 GiB/s usable: under 4 % busy); CPU 82 %
// of 40 threads; VRAM hit 96.0 %; 18.98 expert blobs streamed from RAM per token, 0 from SSD; 7.9 ms per token.
// The cards wait on dependencies (stage hand-offs, host pacing), not on expert bytes crossing a busy link: the busy
// card's misses already stream from RAM through its copy engine on a ~96 % idle link, off the CPU's cores. Moving a
// row onto the waiting card does not move those bytes cheaper (the same DRAM, the same class of link) - and a cold
// blob costs the idle card copy_ms(3 MiB, 11 GiB/s) = 0.27 ms before a row that takes ~0.02 ms to compute, against
// keep_cpu_ms(3 MiB, 25 GiB/s) = 0.12 ms of pool time the CPU spends on that row today. On PCIe 3.0 the copy is 2x
// to 5x the work it removes: the copy cost kills it on our cards (the plan asks to say so plainly - it does; the
// break-even link for these numbers is ~29 GiB/s, Gen4-boundary to Gen5 territory). The estimator prices whatever
// numbers it is given; its off-card verdict on the fleet rig is below the plan's 3 % bar (work_steal_test pins the
// arithmetic), so the switch stays named and OFF and no CUDA/HIP data path was owed: nothing includes this header,
// so an OFF run is bit-identical because the engine does not change at all. Where the numbers differ - a card with
// a cheap link AND a warm hit (a rig whose helper card is genuinely idle and cached: --remote-expert-opt already
// wins there, 59 ms to 34) - the model says what a run would gain before anyone builds it.
//
// Everything here is a pure function of its arguments: no globals, no environment, no device. The engine would read
// the SAGUARO_* switch itself and only ask this module to decide, so an OFF run never calls into it.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core::steal {

// ---- the gate -------------------------------------------------------------------------------------------------

/// What a run has that keeps the decode steal off (the first reason, for the INFO line), or nullptr when it could
/// run. `asked`: SAGUARO_DECODE_WORK_STEAL is on (unset everywhere: the manager's card test decides). `split` /
/// `stages`: a layer split with at least two stage cards - that is where waiting stage cards exist. `peer`: a
/// --peer-device tier (it already owns the second card's spare time). `remote_cache` / `remote_opt`: a spare card
/// is already lent by --expert-cache-device / --remote-expert-opt. `resident_ram`: the experts have a resident RAM
/// copy the idle card may read blobs from (--resident-experts / the expert arena). `same_kernels`: the idle card's
/// architecture runs the primary's hit-path kernels (the bit-identical rows rule, peer_experts.hpp).
struct StealSetup {
    bool asked = false;
    bool split = false;
    int stages = 1;
    bool peer = false;
    bool remote_cache = false;
    bool remote_opt = false;
    bool resident_ram = false;
    bool same_kernels = false;
};

/// Why the decode steal stays off with `s` (the first reason, for the log line), or nullptr when it could run.
inline const char* work_steal_off(const StealSetup& s) {
    if (!s.asked) return "not asked (SAGUARO_DECODE_WORK_STEAL=1)";
    if (!s.split || s.stages < 2) return "not a layer split of two stage cards or more (no waiting stage card to steal to)";
    if (s.peer) return "a --peer-device tier owns the second card";
    if (s.remote_cache || s.remote_opt) return "a spare card already lends this split (--expert-cache-device / --remote-expert-opt)";
    if (!s.resident_ram) return "no resident RAM expert copy for the idle card to read blobs from (--resident-experts)";
    if (!s.same_kernels) return "the idle card runs no bit-identical hit-path kernels";
    return nullptr;
}

// ---- which rows the idle card takes ---------------------------------------------------------------------------

/// The idle card takes a fixed share `share` of the busy stage's missed experts, decided by (layer, expert) alone:
/// the same pair is the helper's every window and every run, so the rows the busy card sums keep one stable order
/// run after run (the prefill helper's rule, prefill_help.hpp's expert_takes; a different salt, so a decode steal
/// and a prompt share do not chase the same pairs). Deterministic - no RNG, no clock - hence bit-identical to
/// itself in any build; monotone: a bigger share never gives back a pair a smaller share took.
inline bool expert_steals(int64_t layer, int64_t expert, double share) {
    if (!(share > 0.0)) return false;
    if (share >= 1.0) return true;
    uint64_t h = (uint64_t) layer * 0xD6E8FEB86659FD93ull ^ (uint64_t) expert * 0xA0761D6478BD642Full;
    h ^= h >> 29; h *= 0xE7037ED1A0B428DBull; h ^= h >> 32;
    return (double) (h % 10000u) < share * 10000.0;
}

// ---- the cost model (the numbers this environment can give without a card) -------------------------------------

inline double gib_of(uint64_t bytes) { return (double) bytes / 1073741824.0; }
inline double ms_at(double gib, double gibs) { return gib / gibs * 1000.0; }

/// The blob's H2D copy over a link of `link_gibs` GiB/s - what a cold steal pays before it computes anything.
inline double copy_ms(uint64_t blob_bytes, double link_gibs) { return ms_at(gib_of(blob_bytes), link_gibs); }

/// One grouped expert row: the card reads the blob once (rows share the read), at `card_gibs` GiB/s.
inline double compute_ms(uint64_t blob_bytes, double card_gibs) { return ms_at(gib_of(blob_bytes), card_gibs); }

/// The rows back to the host: `rows` rows of `n_embd` floats, one small copy over the link.
inline double return_ms(int64_t rows, int64_t n_embd, double link_gibs) {
    return ms_at(gib_of((uint64_t) rows * (uint64_t) n_embd * 4u), link_gibs);
}

/// What a row costs the busy card's CPU pool today: the pool reads the blob at `pool_gibs` GiB/s effective
/// (its share while the whole split feeds from the same RAM). Activation and the row's weighted sum stay on the
/// busy card either way - tiny against the blob read, and unchanged in order by a steal.
inline double keep_cpu_ms(uint64_t blob_bytes, double pool_gibs) { return ms_at(gib_of(blob_bytes), pool_gibs); }

/// A cold steal: the blob crosses to the idle card, one grouped row is computed, the rows come back.
inline double steal_cold_ms(uint64_t blob_bytes, int64_t rows, int64_t n_embd, double link_gibs, double card_gibs) {
    return copy_ms(blob_bytes, link_gibs) + compute_ms(blob_bytes, card_gibs) + return_ms(rows, n_embd, link_gibs);
}

/// A warm steal (the idle card already caches the blob): compute and return only - the shipped helper tiers' cost.
inline double steal_warm_ms(uint64_t blob_bytes, int64_t rows, int64_t n_embd, double link_gibs, double card_gibs) {
    return compute_ms(blob_bytes, card_gibs) + return_ms(rows, n_embd, link_gibs);
}

/// Whether a cold steal is faster than keeping the row on the busy card's CPU pool at all.
inline bool cold_pays(uint64_t blob_bytes, int64_t rows, int64_t n_embd, double link_gibs, double card_gibs,
                      double pool_gibs) {
    return steal_cold_ms(blob_bytes, rows, n_embd, link_gibs, card_gibs) < keep_cpu_ms(blob_bytes, pool_gibs);
}

/// The link speed (GiB/s) at which a cold steal at least ties the CPU pool - the number that says where the idea
/// stops being dead: ~29 GiB/s at 3 MiB, a 25 GiB/s pool and a 180 GiB/s card, i.e. between PCIe 4.0 and 5.0.
/// 0: no link can win (the idle card cannot even compute the row faster than the CPU reads it).
inline double break_even_link_gibs(uint64_t blob_bytes, double pool_gibs, int64_t rows, int64_t n_embd,
                                   double card_gibs) {
    const double left = keep_cpu_ms(blob_bytes, pool_gibs) - compute_ms(blob_bytes, card_gibs);
    if (!(left > 0.0)) return 0.0;
    const double bytes = (double) blob_bytes + (double) rows * (double) n_embd * 4.0;
    return gib_of((uint64_t) bytes) * 1000.0 / left;
}

/// How many rows the idle card that holds the blob can still compute within `idle_ms` of its window: the first row
/// pays the grouped read plus its return, every further row only its return (the read is shared).
inline int64_t warm_rows_within(double idle_ms, uint64_t blob_bytes, int64_t n_embd, double card_gibs,
                                double link_gibs) {
    const double first = steal_warm_ms(blob_bytes, 1, n_embd, link_gibs, card_gibs);
    if (!(idle_ms >= first)) return 0;
    const double per = return_ms(1, n_embd, link_gibs);
    if (!(per > 0.0)) return 1;
    return 1 + (int64_t) ((idle_ms - first) / per);
}

// ---- the off-card estimate -------------------------------------------------------------------------------------

/// One busy stage-card's decode step, as the steal decision prices it. `step_ms`: the wall ms of a batch step;
/// `misses_per_token`: the busy path's expert misses per generated token; `cpu_row_share`: the misses' share the
/// CPU pool computes (the rest already streams through a copy engine on the card's own link - moving those to
/// another card crosses the same DRAM at the same cost and removes nothing, so the estimator prices only these);
/// `pool_gibs`, `link_gibs`, `card_gibs`: the bandwidths keep_cpu_ms / copy_ms / compute_ms want; `warm_hit`: the
/// share of steal targets the idle card caches already (~0 across a split's stages); `critical_share`: the share
/// of the removed time that actually shortens the step (1: the busy card waits on exactly this work; less if its
/// wait is elsewhere). Geometry: `blob_bytes`, `n_embd`, `rows` per stolen expert.
struct DecodeStep {
    double step_ms = 0.0;
    double misses_per_token = 0.0;
    double cpu_row_share = 0.0;
    double pool_gibs = 25.0;
    double link_gibs = 11.0;        // one Gen3 x16's usable rate (the fleet cards; monitor: under 4 % busy)
    double card_gibs = 180.0;       // a T4-class grouped row reads weights at ~0.6 of its 298 GiB/s pin
    double warm_hit = 0.0;
    double critical_share = 1.0;
    uint64_t blob_bytes = 3u << 20;  // UD-Q4_K_XL's expert: the fleet capture says 48.7 GiB over 16,692 slots ~ 3 MiB
    int64_t n_embd = 2560;
    int64_t rows = 2;
};

/// The expected gain in tok/s percent if the steal ran on a step like `s` - 0 when it would slow the step.
inline double steal_gain_pct(const DecodeStep& s) {
    if (!(s.step_ms > 0.0) || !(s.misses_per_token > 0.0) || !(s.pool_gibs > 0.0) ||
        !(s.link_gibs > 0.0) || !(s.card_gibs > 0.0)) return 0.0;
    const double keep = keep_cpu_ms(s.blob_bytes, s.pool_gibs);
    const double warm = std::max(0.0, keep - steal_warm_ms(s.blob_bytes, s.rows, s.n_embd, s.link_gibs, s.card_gibs));
    const double cold = std::max(0.0, keep - steal_cold_ms(s.blob_bytes, s.rows, s.n_embd, s.link_gibs, s.card_gibs));
    const double w = std::clamp(s.warm_hit, 0.0, 1.0);
    const double per_miss = w * warm + (1.0 - w) * cold;
    const double cs = std::clamp(s.cpu_row_share, 0.0, 1.0) * std::clamp(s.critical_share, 0.0, 1.0);
    return std::max(0.0, 100.0 * s.misses_per_token * cs * per_miss / s.step_ms);
}

/// PLAN-x5's bar: a performance idea is built when the off-card estimate clears it, and only then.
inline constexpr double kGainBarPct = 3.0;
inline bool worth_building(double gain_pct) { return gain_pct >= kGainBarPct; }

}  // namespace strata::core::steal
