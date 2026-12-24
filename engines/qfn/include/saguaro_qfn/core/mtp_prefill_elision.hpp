// include/saguaro_qfn/core/mtp_prefill_elision.hpp - which part of the MTP draft layer a prefill batch runs, and for
// which rows.
//
// QEngine's MTPB_KV + MTP_1ROW (the k5 QEngine survey's idea 3, SURVEY.md): a prefill batch that does not end the
// prompt fills only the draft layer's attention cache - its K/V - instead of running the whole draft layer, and
// the batch that ends the prompt runs the rest of the draft layer only for the last row (the one that makes the
// first draft).  QEngine tags both bit-identical: the draft layer's output for the non-last rows is unused, and
// the K/V fill is the same state.
//
// QFN already does this, so there is no new behaviour to switch on - this header is the pure statement of the
// elision the engine's passes already follow, pinned by mtp_prefill_elision_test so the row window cannot drift:
//   * a prefill batch runs the draft layer's front only (its K/V), never its rest (attention, draft head):
//     MtpDrafter::record_forward's K/V-only mode (mtp.cpp, `record_forward(T, -1)` from capture_prefill /
//     capture_prefill_dev) and Prefill::draft_kv's batches (prefill.cpp, which stops at the K/V append);
//   * the rest of the layer, when it runs at all, runs one row at a time: record_forward refuses a full-layer
//     call with T != 1 ("its attention scratch is sized for one"), and MtpDrafter::capture_round - the verify
//     window's catch-up - is exactly MTPB_KV + MTP_1ROW: the layer's front for the window's cells (their K/V),
//     then its rest for the last row only;
//   * a batch fills K/V only for the rows the drafter's window can still reach: first_needed / kv_first_row
//     below, which Prefill::draft_kv and MtpDrafter::prefill both clamp their row range with.
//
// The K/V a K/V-only batch writes is the same state a full-layer batch would write: record_forward's two modes
// share record_front (the front, K/V included) and differ only in whether record_rest (the rest) runs, so
// leaving the rest out changes no K/V - the bit-identity QEngine tags, by construction.
//
// Pure (no GPU, no environment read): the callers pass in what they know.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core::mtp_elision {

/// A prefill batch computes the draft layer's K/V only, never its full layer (record_forward's K/V-only mode;
/// Prefill::draft_kv stops at the K/V append).  The full layer's extra work - record_rest: the attention, the
/// MLP, the final mixer, the head, the draft - is what QEngine's MTPB_KV leaves out of a batch that does not
/// end the prompt.
inline constexpr bool kPrefillRunsKvOnly = true;

/// The rest of the layer, when it runs at all, runs on one row at a time (record_forward refuses a full-layer
/// call with T != 1).  QEngine's MTP_1ROW: the batch that ends the prompt runs the rest only for the last row.
inline constexpr int kFullLayerRows = 1;

/// first_needed's safety margin below the drafter's window (the - 64): a round can still read a cell a little
/// past the window's strict edge, so the first needed cell is kept 64 below it.
inline constexpr int64_t kWindowMargin = 64;

/// The first cell a drafter round can still read.  Rows before it are outside the window and need no K/V.
/// 0 when the window is unbounded (window <= 0) or the prompt length is not yet known (prompt_len <= 0), which
/// leaves every row needed.  Negative when the window plus margin covers the whole prompt: the callers clamp
/// it at 0 (kv_first_row), so every row of the chunk is then filled.
inline int64_t first_needed(int64_t window, int64_t prompt_len) {
    return (window > 0 && prompt_len > 0) ? prompt_len - window - kWindowMargin : 0;
}

/// The chunk-local first row a prefill chunk that starts at cell `cell0` fills K/V for: the window's first cell
/// relative to the chunk, clamped at 0.  r0 at or past the chunk's row count means the chunk lies entirely
/// before the window and fills nothing (Prefill::draft_kv's `if (r0 >= n) return true`).
inline int64_t kv_first_row(int64_t first_needed, int64_t cell0) {
    return std::max<int64_t>(0, first_needed - cell0);
}

}  // namespace strata::core::mtp_elision