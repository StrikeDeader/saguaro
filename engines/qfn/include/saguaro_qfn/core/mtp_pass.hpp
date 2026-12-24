// include/saguaro_qfn/core/mtp_pass.hpp - SAGUARO_MTP_DRAFT_PASSES (default off): the host-side rules of a batch
// round's MTP drafts running in passes over the drafting slots, kept apart so they can be tested without a
// GPU (unit test: tests/core/mtp_pass_rows_test.cpp).  The runner itself (mtp.hpp /
// src/core/mtp_pass.cpp) is the GPU half.
//
// The per-slot path (MtpDrafter::draft_launch, generate.cpp's pm_verdict) gives every drafting slot its own
// round graph and one step graph per further draft, each a full-layer forward over that slot's rows: a round
// of S slots reads the draft layer's weights S times per draft step (the shape basalt's #2022 describes -
// "a 16-slot round spent most of its draft phase re-reading the same weights 16 times").  A pass round keeps
// every slot's window catch-up (its front's K/V appends) on the slot's own drafter, then runs the layer's
// REST for all slots' rows in one graph per draft step: the first draft from one pass over the seeded rows
// (each slot's accepted row's intermediates), each further draft from one pass over the rows the previous
// pass picked.  The kernels are the multi-row forms the window's T rows already run through (the mmvq /
// router-multi / grouped-expert / combine-multi / gr-read-multi / head forms, the attention's
// qsa_decode_attn_batch_rows over the participants' own pools), each row bitwise what the one-row call gives
// it - so the drafts, the probabilities and the K/V cells written are the per-slot path's.
//
// A pass's rows are the drafting slots' chain rows, one each (at most the window's row count, so at most
// kAttnRowsMax), and every participant drafts the same number of tokens: a round whose slots' own chain
// bounds differ (a slot's context near its end) goes slot by slot instead, so its drafts stay the per-slot
// path's exactly.  The rules below are the host arithmetic of that; the runner adds the mode refusals
// (coupled sampling, the chain rule, the forcing graphs, the route-resident bias) and the graph work.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

/// A slot's own chain bound - the drafts its round and steps can make: the window's width less the first
/// draft's row, the setup's cap, and the cells its K/V has left past the accepted row (MtpDrafter's
/// stage_round: min(max_t - 1, max_drafts, max_cells - (p + a)), never below zero).
inline int mtp_pass_slot_steps(int max_t, int max_drafts, int64_t max_cells, int64_t cell) {
    const int64_t n = std::min<int64_t>(std::min<int64_t>(max_t - 1, max_drafts), max_cells - cell);
    return (int) std::max<int64_t>(0, n);
}

/// The round's uniform draft count, or -1 when the round goes slot by slot: fewer than two participants
/// (one slot drafts alone on its own graphs), the participants' bounds not all the same once the launch's
/// own cap is on them (a slot near its context's end would draft fewer than the others - the per-slot path
/// gives each its own), or nothing to draft at all.
inline int mtp_pass_drafts(const int* bounds, int n, int n_drafts) {
    if (n < 2) return -1;
    const int d = std::min(bounds[0], n_drafts);
    for (int i = 1; i < n; ++i)
        if (std::min(bounds[i], n_drafts) != d) return -1;
    return d >= 1 ? d : -1;
}

/// The cell a pass's row drafts at: the first draft at the accepted row's cell (p + a), each further pass
/// one cell past the one before - coupled_draft_cell's p + a + j, the cell the per-slot step graphs stage.
inline int64_t mtp_pass_cell(int64_t p, int64_t a, int j) { return p + a + j; }

/// The step record of a pass row (stage_round's put()): the cell, the cell after it, its quarter, and the
/// cell again - the K/V append and the attention read the four together.
inline void mtp_pass_step_record(int64_t cell, int32_t* rec) {
    rec[0] = (int32_t) cell;
    rec[1] = (int32_t) (cell + 1);
    rec[2] = (int32_t) ((cell + 1) / 4);
    rec[3] = (int32_t) (cell + 1);
}

/// The row's rotary positions: the slot's resolved cell offset on every head, the session's rope offset on
/// it (stage_round's put(): h_pos_[row * NH + h] = c[0] + rope_off()).
inline void mtp_pass_pos_row(int32_t resolved, int64_t rope_off, int32_t* pos, int n_head) {
    for (int h = 0; h < n_head; ++h) pos[h] = resolved + (int32_t) rope_off;
}

/// Why a round will not run in passes (kMtpPassYes: it will).  The counts and the bounds' uniformity are
/// the rules above; the runner adds the per-slot mode refusals (a coupled drafter, a chain rule, the
/// forcing graphs, the route-resident bias, mixed K/V formats or cards) and the row count against the
/// attention's per-launch rows.
enum MtpPassNo { kMtpPassYes = 0, kMtpPassTooFew, kMtpPassTooMany, kMtpPassBounds, kMtpPassMode };

inline int mtp_pass_no(int participants, int max_rows, int drafts) {
    if (participants < 2) return kMtpPassTooFew;
    if (participants > max_rows) return kMtpPassTooMany;
    if (drafts < 1) return kMtpPassBounds;
    return kMtpPassYes;
}

/// Whether a window's drafting members gather into a pass round (the engine's gather gate, generate.cpp's
/// pm_verdict): the switch on, the runner set up, and no round in flight (another group's).  The runner is
/// "set up" only when its setup AND prepare succeeded - and its setup runs on the shared weights' card (a
/// layer split's last stage, where the solo drafter's dense weights and experts live, not wherever the
/// engine's thread happens to be: MtpDrafter::load takes the drafter's device from the current one and its
/// shared-weights check compares the two).  A setup that failed leaves the runner unset and every round
/// slot by slot: a default-off speed switch never stops a server from starting.
inline bool mtp_pass_gather(bool passes_on, bool runner_ok, bool runner_live) {
    return passes_on && runner_ok && !runner_live;
}

}  // namespace strata::core