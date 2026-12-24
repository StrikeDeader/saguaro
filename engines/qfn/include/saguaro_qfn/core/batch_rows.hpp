#pragma once
// The row layout of a batch window (Verifier::stage_batch), as pure logic so a CPU test can pin it down.
//
// A batch window carries S rows, each a token of one slot.  A slot owns one row (plain --batch) or a contiguous group
// of rows at consecutive positions (--batch-mtp: the slot's current token and its MTP proposal; a layer split's every
// stage sees the same layout).  The rows travel between the stages of a layer split in hand-off buffers of
// `handoff_rows` rows, the window's group starting at row `hbase`.

#include <algorithm>
#include <cstdint>

namespace strata::core {

/// nullptr when the layout is valid, else why not.  `rows[t]` is row t's slot, `pos[t]` its position.  `n_slots`: the
/// slots the verifier holds; `max_t`: its window capacity; `via_handoff`: the stage hands its rows on or takes them from
/// another stage (a layer split), so [hbase, hbase + S) must fit the `handoff_rows` rows of the hand-off buffers.
inline const char* batch_rows_error(const int* rows, int S, const int64_t* pos, int n_slots, int max_t, int hbase,
                                    bool via_handoff, int handoff_rows) {
    if (S < 1 || S > max_t || hbase < 0 || (via_handoff && hbase + S > handoff_rows))
        return "verify: batch rows out of range (init_slots)";
    for (int t = 0; t < S; ++t) {
        if (rows[t] < 0 || rows[t] >= n_slots) return "verify: a batch row's slot is out of range";
        for (int u = 0; u < t - 1; ++u)
            if (rows[u] == rows[t] && rows[t - 1] != rows[t]) return "verify: a slot's proposed rows must be contiguous";
        if (t > 0 && rows[t] == rows[t - 1] && pos[t] != pos[t - 1] + 1)
            return "verify: proposed rows must have consecutive positions";
    }
    return nullptr;
}

/// P124w (SAGUARO_ELASTIC_SLOTS): the first row whose position lands at or past the cells its slot's session has
/// backed, or -1 when every row reads inside them.  `backed[t]` is row t's session's `SessionState::slot_cells`:
/// the cells an elastic `--batch` slot session (session_init's `slot` 2) holds mapped NOW - `session_slot_fit`
/// maps VMM chunks up and gives them back; -1 marks a session that is not an elastic slot session, whose cells
/// are backed whole.  A batch row past `slot_cells` reads addresses the session has given back, which is an
/// illegal memory access on the GPU - the candidate the mangonel verify-batch crashes pointed at.
inline int first_row_past_backed(int S, const int64_t* pos, const int64_t* backed) {
    for (int t = 0; t < S; ++t)
        if (backed[t] >= 0 && pos[t] + 1 > backed[t]) return t;
    return -1;
}

/// hip-batch-fault-226k: the bound a batch window's row is checked against is NOT the slot's VRAM ring alone
/// (`SessionState::slot_cells`).  A window over a streamed (--kv-resident) slot also indexes, by the same cell, the
/// device follow state's page table and pooled keys, the RoPE rows it rotates positions through, and the pinned host
/// copy - every one of them a VMM range whose mapped prefix `session_slot_fit` grows and a trim / give-way can pull
/// back on its own.  `slot_cells` counts only the K/V ring; a row can sit inside it while sitting past one of those
/// arrays' mapped prefix, and read a VMM address the session has already given back - the same illegal memory access
/// the slot_cells check exists to catch (P124w), which on an RDNA4 card under a batch window is the "unspecified
/// launch failure" that leaves the card unusable until a reboot.  `session_backed` is the session's
/// `session_backed_cells` - the fewest cells ALL of those arrays are backed for at once.  The row is bounded by the
/// smaller of the two.  `slot_cells` < 0 (a session that is not an elastic slot, backed whole) stays -1: never past.
inline int64_t batch_row_bound(int64_t slot_cells, int64_t session_backed) {
    if (slot_cells < 0) return -1;
    if (session_backed < 0) return slot_cells;
    return std::min(slot_cells, session_backed);
}

}  // namespace strata::core
