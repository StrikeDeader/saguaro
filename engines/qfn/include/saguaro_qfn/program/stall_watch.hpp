// include/saguaro_qfn/program/stall_watch.hpp - PLAN-no-hard-stalls step 2: the batch stall detector's policy.
//
// A hard stall is a stretch where NO batch window ran while slots were decoding - every slot decoding nothing for
// seconds because one operation on the serve loop held it (an elastic-idle park's save, a turn capture's device->host
// copies, an admission's slot grow, a restore moving into a slot).  The engine wraps each operation that can hold the
// loop in a phase marker and, the moment the gap since the last batch window passes SAGUARO_STALL_WARN_MS while slots
// were decoding, says one line naming the operation that held it:
//
//     saguaro batch: stall <N> ms: <the step that held the loop>
//
// so every future stall names its cause in the log instead of leaving a silent gap (mangonel 12-07 11:42:32: a
// 6.2 s all-card-idle gap no line explained).  This header is the decision and the knob's parsing - pure (no GPU, no
// clock, no environment read of its own): generate.cpp passes in what it knows (the gap, whether slots were
// decoding, whether this stall was already said) and applies what comes back.  The watchdog itself is exact and costs
// a couple of clock reads per operation; it never changes a token.
//
// The gap is measured from the last batch window that COMPLETED.  Each wrapped operation checks on its way out: the
// first one whose exit leaves the gap over the bar is the one that held the loop (the operations before it exited
// under the bar), so the line names it.  One line per stall: the engine says it once and stays quiet until the next
// batch window resets the gap.
#pragma once

#include <cstdlib>

namespace strata::program {

/// The detector's default bar: SAGUARO_STALL_WARN_MS unset means 1500 ms.
constexpr int64_t kStallWarnMsDefault = 1500;

/// The bar from SAGUARO_STALL_WARN_MS's value: unset is the 1500 ms default, a value over 0 is that many ms, 0 or
/// below (or anything unparsable as a positive) turns the detector OFF (the engine then checks nothing).  The engine's
/// getenv result goes in (nullptr: unset).
inline int64_t stall_warn_ms(const char* v) {
    if (v == nullptr) return kStallWarnMsDefault;
    const long long ms = std::atoll(v);
    return ms > 0 ? ms : 0;
}

/// Whether a stall is due to be said now.  `gap_ms` is the time since the last batch window completed, `decoding`
/// slots were decoding (a stall only matters while there is something to stall), `said` this stall was already said
/// (one line per stall: the engine stays quiet until the next window resets the gap), `warn_ms` the bar (<= 0: off).
inline bool stall_due(double gap_ms, bool decoding, bool said, int64_t warn_ms) {
    if (warn_ms <= 0) return false;          // (SAGUARO_STALL_WARN_MS=0: the detector is off)
    if (!decoding) return false;             // (nothing decoding: a quiet engine stalling holds nothing)
    if (said) return false;                  // (this stall was already named)
    return gap_ms > static_cast<double>(warn_ms);
}

/// The gap anchor after a new answer is admitted (PLAN gate-read-stall (a), CORRECTION 12-08 13:10): a hard stall
/// is a stretch where no batch window ran WHILE a slot had an answer in progress.  A stretch of the gap the engine
/// spent idle - no slot answering, nothing in flight - is the workload's pause between one answer's end and the
/// next request's admission, and is not a stall: the CORRECTION's three gate gaps (Paul's 55,871 ms and 113,306 ms,
/// mortar's 10,051 ms) were exactly this - the pause counted against the first wrapped operation to exit after the
/// next admission, whose slot was already active.  When the admitted answer is the first since the engine went idle
/// (`was_idle`), the gap restarts from the admission (`admitted_at`); otherwise (a slot was answering, or a group
/// was in flight) it keeps the last window's anchor.  Templated on the time point: generate.cpp passes its
/// Clock::time_point, the unit test passes doubles.
template <class T>
inline T gap_anchor_after_admit(T last_window, T admitted_at, bool was_idle) {
    if (!was_idle) return last_window;
    return admitted_at > last_window ? admitted_at : last_window;
}

}  // namespace strata::program