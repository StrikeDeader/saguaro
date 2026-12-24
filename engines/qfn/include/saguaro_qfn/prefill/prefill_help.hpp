// include/saguaro_qfn/prefill/prefill_help.hpp - the layer split's idle-card prompt help, extended past a one-chunk
// prompt (SAGUARO_PREFILL_HELP_MULTI, opt-in; header-only: the decisions are arithmetic, no GPU).
//
// SAGUARO_PREFILL_HELP (the shipped feature) lends a layer split's idle stage the GPU of the stage beside it for a
// ONE-chunk prompt: the stages then run one after the other, so while this stage reads the prompt the next stage's
// card idles and streams + computes a share of this stage's non-resident experts over its own PCIe link.  A
// multi-chunk prompt runs the stages as a PIPELINE (stage s reads chunk c while stage s+1 reads chunk c-1), so nobody
// idles and the shipped feature declines (prefill.cpp: `helped = single_chunk && ...`).
//
// The live multi-GPU config does not read prompts that way at all: SAGUARO_BATCH_READS=1 with
// SAGUARO_SLOT_ADMIT_MULTI admits every request beside the decoding slots and reads it through the prompt queue, whose
// worker runs the chunk loop (Prefill::enqueue's thread -> Prefill::run_impl with a job).  A long prompt is sliced
// across the queue's chunks there and its pieces still flow stage to stage, so the idle-card help has to work on that
// path too - which the fill-chunk rule cannot decide on its own: on a queued read the neighbour stage may be reading
// the CHUNK BEFORE this one (that is what the queue is for), so whether its card idles and its prompt buffers are free
// is a per-chunk fact, not a property of the prompt.  The rule the engine applies there is neighbour_idle_to_lend:
// lend only once the owner's hand-off of the chunk before this one has RETURNED (the neighbour synced its card and got
// nothing else - the owner's hand-off is the only thing that ever feeds it work).
//
// DS4's read helper (src/ds4, DS4_READ_HELP, a long read -11.7 %) reads the same rig a different way: an earlier
// stage (the owner) pushes a fixed share of its streamed experts onto a later stage's card (the helper) at
// layer-chunk granularity, driven by the OWNER's thread, with the helper's own work running beside it; the waits
// between the cards are all on the GPUs.  The first long read with DS4_SPLIT=7,7,13,13 hung there (2 of 3 loads):
// the owner's thread blocked issuing its share onto the helper while the helper's own thread had queued the chunk
// behind the hand-off wait that needs the owner's same chunk - the launch-queue cycle.  The fix (8d73f40) is an
// ordering guard: a helper after its owner starts chunk k only once the owner has PUT all of chunk k's layers on its
// streams.  This header holds that decision and the rest of the arithmetic the QFN extension needs, so the schedule,
// the share and the guard are checkable without a GPU; the CUDA/HIP data path (the copies, the MMQ share, the
// helper's own scratch) stays in prefill.cpp, behind the same switch.
//
// Everything here is a pure function of its arguments: no globals, no environment, no device.  The engine reads the
// SAGUARO_* switches itself (prefill.cpp) and only asks this module to decide, so an OFF run never calls into it.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::prefill::help {

// ---- the gate -----------------------------------------------------------------------------------------------

/// What a run has that keeps the multi-chunk help off (the first reason, for the INFO line), or nullptr when it can
/// run.  `asked`: SAGUARO_PREFILL_HELP_MULTI is on; `split_help`: SAGUARO_PREFILL_HELP is on (the base feature, whose
/// per-chunk peer path the extension reuses); `multi_gpu` / `stages`: it is a layer split of at least two stages;
/// `mmq`: the stage is on the MMQ prompt path (the peer computes on MMQ only); `peer`: a --peer-device peer is set
/// (the peer already owns the second card); `helper`: the stage has a helper (the next stage's prompt path);
/// `fused_ring`: the fused-MoE ring layout is in use (the shipped one-chunk help declines it too); `single_chunk`:
/// the prompt is one chunk read by `run` (the shipped feature covers it - a ONE-chunk read through the queue is NOT
/// covered, the shipped help needs a run without a job, so the queue path lends on its own window there too);
/// `queued`: the read goes through a queued / batched job (the queue's worker runs its chunk loop, its chunk size is
/// the queue's).  The gate does not refuse those: the chunks of one prompt still flow stage to stage there, so the
/// help runs where the neighbour genuinely idles - which neighbour_idle_to_lend decides per chunk, next to the lend.
struct MultiHelpSetup {
    bool asked = false;
    bool split_help = false;
    bool multi_gpu = false;
    int stages = 1;
    bool mmq = false;
    bool peer = false;
    bool helper = false;
    bool fused_ring = false;
    bool single_chunk = false;
    bool queued = false;
};

/// Why the multi-chunk help stays off with `s` (the first reason, for the log line), or nullptr when it runs.  Off by
/// default: `asked` is SAGUARO_PREFILL_HELP_MULTI, unset everywhere until the manager's card test.  A queued / batched
/// read passes the gate: its chunks come from the queue's worker but still flow stage to stage, and the per-chunk
/// window (neighbour_idle_to_lend) is what decides chunk by chunk whether the neighbour's card is free to lend to.
inline const char* multi_help_off(const MultiHelpSetup& s) {
    if (!s.asked) return "not asked (SAGUARO_PREFILL_HELP_MULTI=1)";
    if (!s.split_help) return "SAGUARO_PREFILL_HELP is off (no idle-stage peer to reuse)";
    if (!s.multi_gpu || s.stages < 2) return "not a layer split of two stages or more";
    if (s.single_chunk && !s.queued) return "one chunk: SAGUARO_PREFILL_HELP already lends the idle card";
    if (!s.helper) return "this stage has no helper (the next stage is on the same GPU)";
    if (!s.mmq) return "not on the MMQ prompt path";
    if (s.peer) return "a --peer-device peer owns the second card";
    if (s.fused_ring) return "the fused-MoE ring layout (the one-chunk help declines it too)";
    return nullptr;
}

// ---- which experts the helper takes -------------------------------------------------------------------------

/// The helper takes a fixed share `share` of the owner's streamed experts, decided by (layer, expert) alone - the
/// same expert is the helper's in every chunk and every run, so the rows the owner sums and the rows the helper sums
/// are combined in a stable order (DS4's read_help_takes: the sums' order is the same run after run).  Deterministic
/// (a mix of the two ids, no RNG, no clock), so it is bit-identical to itself whatever the build.
inline bool expert_takes(int64_t layer, int64_t expert, double share) {
    if (!(share > 0.0)) return false;
    if (share >= 1.0) return true;
    uint64_t h = (uint64_t) layer * 0x9E3779B97F4A7C15ull ^ (uint64_t) expert * 0xC2B2AE3D27D4EB4Full;
    h ^= h >> 29; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 32;
    return (double) (h % 10000u) < share * 10000.0;
}

// ---- the ordering guard (DS4 help-guard 8d73f40) --------------------------------------------------------------

/// A helper after its owner may start chunk `k` on its card only once the owner has put all of chunk `k`'s layers on
/// its own streams - i.e. once the owner's chunk watermark `owner_put` has reached `k`.  Below that the helper's own
/// chunk-k work would be queued ahead of the hand-off that waits on the owner's same chunk, and its launches onto
/// this card would block the owner's issue: the launch-queue cycle 8d73f40 broke.  `owner_put` is the last chunk the
/// owner's thread put (its own thread publishes it after it queued that chunk's work); -1: nothing yet this run.
inline bool may_start_chunk(int64_t owner_put, int64_t k) {
    if (k <= 0) return true;             // chunk 0: nothing of the owner precedes it to wait on
    return owner_put >= k;               // owner already put chunk k (or ran past it)
}

/// A helper runs at most one chunk ahead of its owner (DS4 f548a05, before the guard it gated only k >= 1): it may
/// not start chunk `k` while a chunk strictly before it has not gone through every stage.  `last_global` is the last
/// chunk that finished on every stage (-1: none); a helper may start `k` once `k - last_global <= 1`.
inline bool helper_within_one_ahead(int64_t last_global, int64_t k) {
    if (k <= 0) return true;
    if (last_global < 0) return k <= 0;   // nothing finished yet: only chunk 0 may go
    return k - last_global <= 1;
}

/// The lend window read from the OWNER's side - what the batched / queued read applies per chunk, where "the prompt's
/// fill chunk" says nothing (a queued neighbour is usually mid-chunk of the read before this one).
/// `prev_handoff_done`: this stage's hand-off of the chunk BEFORE this one has RETURNED - the neighbour ran its whole
/// run_impl for it, which ends with its compute stream synced (its card idle) and its prompt buffers released, and it
/// can have started nothing since: the owner's hand-off is the only thing that ever queues work on that card (a decode
/// turn waits until no stage holds a chunk, SAGUARO_BATCH_READS_DECODE_WINDOWS, and this chunk holds one from its top
/// until the peer settled below it).  `helper_last_put`: the neighbour's own chunk watermark (DS4's PUT, the last chunk
/// its thread put), `k`: this chunk's index in the same counting - the numeric half of the window IS
/// helper_within_one_ahead, one source of truth: a helper never runs more than one chunk ahead of what its owner handed
/// it (f548a05), so having finished chunk k-1 means its put reached k-1.  A stage's first chunk (k = 0) never waits:
/// nothing precedes it.
inline bool neighbour_idle_to_lend(bool prev_handoff_done, int64_t helper_last_put, int64_t k) {
    if (!prev_handoff_done) return false;   // still reading the chunk before this one (or its launch is queued)
    return helper_within_one_ahead(helper_last_put, k);
}

// ---- which card is idle when ----------------------------------------------------------------------------------

/// The strict pipeline of a layer split (stage s reads chunk c while s+1 reads c-1), counted STATICALLY (what the
/// prompt itself says, with no hand-off state): the next stage is handed chunk c only after this stage finished and
/// handed off chunk c, so while this stage reads chunk 0 the next stage has nothing of its own yet (idle: the fill).
/// From chunk 1 on it reads the chunk before this one: busy UNLESS it fell behind - and that is a fact about the
/// running queue, not about the prompt, so on the live path the window is neighbour_idle_to_lend per chunk.  What this
/// rule does say on its own: a helper sharing the neighbour's BUSY card (DS4's full read win) still needs a scratch of
/// the helper's own (not its borrowed prompt buffers, which its own chunk is using) - future work, the guard above
/// already makes it safe to turn on.
inline bool chunk_is_idle_window(int64_t k) { return k <= 0; }

/// The chunks of an `nk`-chunk read a later stage's card idles on by the STATIC rule alone, from the owner's point of
/// view: the fill chunk 0 (at most; the drain happens on a stage's own give-back, not its read loop).  The dynamic
/// window adds every further chunk whose previous hand-off had already returned - counted on the card, not here.
inline int64_t idle_owner_chunks(int64_t nk) { return nk > 0 ? 1 : 0; }

/// The chunks of the read `s` (0 = first stage) helps on, for the static fill window: the first stage's helper (stage 1)
/// idles on chunk 0, and so on down the chain.  On the strict pipeline every stage helps on its own chunk 0 only.
inline int64_t help_chunks_for_stage(int64_t nk) { return nk > 0 ? std::min<int64_t>(nk, idle_owner_chunks(nk)) : 0; }

// ---- the off-card cost model (the numbers this environment can give without a card) ---------------------------

/// One stage-chunk's time as tokens of streamed experts, the model --prefill-pipe uses (pipeline_chunk's cost): a
/// chunk of `c` tokens on a stage costs the streamed experts (~`c` token-times) plus a fixed stage-chunk overhead of
/// `r` tokens (b/a in tokens, the rig's measured per-chunk cost).  The whole read of `n` tokens in chunks of `c` on
/// `stages` stages then costs `k*r + n + (stages-1)*(r + min(c, n))` token-times (k chunks, the pipeline's fill+drain
/// on the front of the last stage).  Same formula as prefill.cpp's pipeline_chunk, kept here so the help's speed-up
/// can be priced against today's read without a GPU.
inline double pipeline_cost(int64_t n, int64_t chunk, int stages, double r) {
    if (n <= 0 || chunk <= 0 || stages < 1) return 0.0;
    const int64_t k = (n + chunk - 1) / chunk;
    const int64_t s1 = stages - 1;
    return (double) k * r + (double) n + (double) s1 * (r + (double) std::min(chunk, n));
}

/// The read's time with the multi-chunk help, priced on the same model.  On each of the `help_n` chunks a stage
/// lends its idle neighbour, the neighbour computes `share` of that stage's streamed experts over its own PCIe link;
/// the hand-over of the activations there and the rows back is `handover` tokens' worth, paid per helped chunk
/// whatever the share (the shipped one-chunk help measured it rising with T, which is why its share falls: the
/// streamed bytes are flat in T but the copies are not).  A helped chunk of `c` tokens therefore drops from `c + r`
/// to `c*(1 - share*(link)) + r + handover`, `link` being how much of the share's time the helper actually removes
/// (1 = it keeps pace; the copies and the helper's own work lower it).  Returns the read's total token-times.
inline double pipeline_cost_helped(int64_t n, int64_t chunk, int stages, double r, int64_t help_n, double share,
                                   double link, double handover) {
    if (n <= 0 || chunk <= 0 || stages < 1) return 0.0;
    const int64_t k = (n + chunk - 1) / chunk;
    const int64_t s1 = stages - 1;
    const double per_chunk = (double) chunk;   // a full chunk's streamed-expert token-times
    const double keep = 1.0 - std::clamp(share, 0.0, 1.0) * std::clamp(link, 0.0, 1.0);   // the owner keeps this part
    const int64_t h = std::min<int64_t>(k, std::max<int64_t>(0, help_n));
    const int64_t last = n - (k - 1) * chunk;   // the last chunk's tokens (a partial tail)
    double expert_time = 0.0;
    for (int64_t i = 0; i < k; ++i) {
        const double base = (i == k - 1) ? (double) last : per_chunk;
        expert_time += (i < h ? base * keep : base) + r + (i < h ? handover : 0.0);
    }
    return expert_time + (double) s1 * (r + (double) std::min(chunk, n));
}

/// The read's speed-up (old / new, > 1 is a win) on the two models above.  Returns 1 (no change) when the new cost is
/// not smaller, so a caller never claims a win the model does not show.
inline double pipeline_speedup(int64_t n, int64_t chunk, int stages, double r, int64_t help_n, double share,
                               double link, double handover) {
    const double old_ms = pipeline_cost(n, chunk, stages, r);
    const double new_ms = pipeline_cost_helped(n, chunk, stages, r, help_n, share, link, handover);
    if (!(new_ms > 0.0) || new_ms >= old_ms) return 1.0;
    return old_ms / new_ms;
}

}  // namespace strata::prefill::help
