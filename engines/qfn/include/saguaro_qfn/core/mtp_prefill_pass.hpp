// include/saguaro_qfn/core/mtp_prefill_pass.hpp - the MTP drafter's prompt pass over one chunk (MtpDrafter::prefill):
// which groups run, and the order a pass that replays graphs baking the drafter's elastic host-copy bases takes.
//
// Issue #31 (one P40, Windows, --kv-resident 32768): a card that cannot use a registered page's host address keeps
// the K/V host copies in prefix mode (layer.cpp, P124e), where a grow re-registers each array's prefix and its
// device alias MOVES (the pool epoch bumps).  The drafter's rounds checked the epoch; its prompt pass did not.  The
// prefill graphs captured during the first conversation (the drafter's copy backed 32768 cells) were replayed after
// the next conversation's admit grew the copy to 65536 cells, through the dead alias: "mtp prefill: an illegal
// memory access" on the first group the drafter's window reaches (the last chunk, at 28,672 of 35,030).
//
// The pass therefore (1) prepares once - grows the registration over every cell it writes and drops the graphs a
// remap staled (host_graphs_prepare's order) - and (2) launches each group through host_gated_launch, so no graph
// is replayed against a stale epoch even when a give-back lands between the capture and the launch.
//
// Pure (no GPU): the drafter passes the CUDA steps in; tests/core/mtp_prefill_pass_test.cpp drives the same
// schedule with a fake prefix-mode pool.
#pragma once

#include "saguaro_qfn/core/host_gate.hpp"
#include "saguaro_qfn/core/mtp_prefill_elision.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::core::mtp_prefill_pass {

/// kSkipped: prepare could not back the chunk's cells (a SAGUARO_KV_HOST_MIB cap, a RAM / driver refusal) - nothing
/// launched.  kRefused: every gated try lost to a give-back.  kFailed: a capture or launch failed (a CUDA error).
enum class Result { kOk, kFailed, kRefused, kSkipped };

/// #31 review S1 (degrade, don't stop): a skipped or refused pass leaves the drafter without those cells' K/V - lower
/// acceptance, and its rounds refuse to draft while the copy stays short - but the target answers the request as
/// before; only a CUDA failure ends it.
inline bool request_continues(Result r) { return r != Result::kFailed; }

/// The pass over a chunk of `n` rows from `cell0`, groups of up to `max_t` rows; groups wholly before
/// `first_needed` are elided (mtp_prefill_elision.hpp).
///   prepare(end_cell)  grow the host registration over [0, end_cell) and drop stale graphs (once, before any group)
///   capture(T)         the group graph for T rows (a no-op when captured)
///   hold(f)            run f inside the host pool's reader gate (enqueues only, never a sync)
///   stale()            have the host bases the graphs baked moved?
///   recapture(T)       drop every graph and capture T again (outside the gate)
///   launch(c, T)       enqueue group [c, c + T) (inside the gate)
///   after(c, T)        what follows the enqueue outside the gate (the per-group sync path's sync)
template <class Prepare, class Capture, class Hold, class Stale, class Recapture, class Launch, class After>
inline Result run(int64_t n, int64_t cell0, int max_t, int64_t first_needed, int tries, Prepare&& prepare,
                  Capture&& capture, Hold&& hold, Stale&& stale, Recapture&& recapture, Launch&& launch, After&& after) {
    if (n <= 0 || max_t < 1 || cell0 + n <= first_needed) return Result::kOk;   // (nothing the window reaches)
    if (!prepare(cell0 + n)) return Result::kSkipped;
    for (int64_t c = 0; c < n; c += max_t) {
        const int T = (int) std::min<int64_t>(max_t, n - c);
        if (cell0 + c + T <= first_needed) continue;
        if (!capture(T)) return Result::kFailed;
        const HostLaunch r = host_gated_launch(tries, hold, stale, [&] { return recapture(T); },
                                               [&] { return launch(c, T); });
        if (r == HostLaunch::kRefused) return Result::kRefused;
        if (r == HostLaunch::kFailed) return Result::kFailed;
        if (!after(c, T)) return Result::kFailed;
    }
    return Result::kOk;
}

/// A group's input records, as both prefill loops stage them: token, the step row (cell, cell + 1, (cell + 1) / 4,
/// cell + 1) and every head's position cell + rope_off.  #31 review: the E-4 loop left rope_off out, so past 262K
/// (a conversation at rope_level 1) the drafter's prompt K were rotated on the plain table and its rounds' Q on YaRN's.
inline void fill_records(int32_t* tok, int32_t* step, int32_t* pos, int64_t n, int64_t cell0, const int32_t* next,
                         int64_t n_head, int64_t rope_off) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t cell = cell0 + i;
        tok[i] = next[i];
        step[i * 4 + 0] = (int32_t) cell;
        step[i * 4 + 1] = (int32_t) (cell + 1);
        step[i * 4 + 2] = (int32_t) ((cell + 1) / 4);
        step[i * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < n_head; ++h) pos[i * n_head + h] = (int32_t) (cell + rope_off);
    }
}

/// The stamp a capture leaves on a graph SET (one stamp for every graph the drafter holds): a capture that joins
/// a set already stale keeps the old stamp, so the next check still finds the set stale and drops it whole.
/// Refreshing it there vouched for the older graphs' dead bases (a round or pass capture after a remap hid the
/// prefill graphs' staleness).  A drop re-stamps directly.
inline uint64_t stamp_on_capture(uint64_t stamp, uint64_t now) {
    return host_graph_stale(stamp, now) ? stamp : now;
}

}  // namespace strata::core::mtp_prefill_pass
