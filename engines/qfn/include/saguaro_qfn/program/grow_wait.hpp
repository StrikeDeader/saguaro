// include/saguaro_qfn/program/grow_wait.hpp - 1.3.11 (grow-or-wait-1311): what a decoding slot does when its context
// grow found no room (generate.cpp's slot_grow_or_end and slot_yarn).
//
// Ken's binding rule: a conversation within --max-context is never refused for memory - the engine makes room
// (the expert cache gives way, idle conversations park) or the answer WAITS.  1.3.10 ended such a slot
// (slot_end's "ram" / "vram"), and the driver turned that into a 503 AFTER the answer was already streaming
// (serve/qfn_engine.py's raise_bad_finish).  This header is the decision, pure (no GPU, no clock, no engine
// state): given the fit's answer, which memory failed, what the RAM give-way answered, whether another
// conversation still holds or runs memory that could come back, and how many tokens the slot has produced, the
// slot Runs, WAITS, ends with `length` (truly at --max-context / the slot budget - its end is kept), or ends
// with the clear memory error.
//
// The one case the wait can never answer is the last: the RAM give-way is exhausted (no idle conversation left
// to park, the conversation cache empty), nothing else holds or runs memory whose end could give room back,
// and the request has produced nothing yet - a clear error before any output.  Mid-answer the wait goes on,
// logged (the give-way and the heartbeats keep the request alive); a VRAM short is never provably impossible
// (the card's free VRAM can come back from outside the engine), so it always waits.  The driver-side bound
// for a wait that can never be answered is wait-forever-refusal's, the same release.
#pragma once

#include <cstdint>

namespace strata::program::grow_wait {

/// The fit's answer (generate.cpp's slot_fit): Ready, NoRoom, or Busy (a card's cache could give but is busy -
/// the caller tries again when it is quiet).
enum class Fit { Ready = 0, NoRoom = 1, Busy = 2 };

/// The RAM give-way's answer (generate.cpp's ram_reclaim): not run (no give-way to run), gave a conversation's
/// room (the caller refits), exhausted (nothing left to give), or busy (the pipeline drains first).
enum class Reclaim { NotRun = -1, Gave = 0, Exhausted = 1, Busy = 2 };

/// What the slot does now.
enum class Verdict { Run, Wait, EndLength, EndMemory };

/// The wait's pace: a waiting slot's next retry - and the give-way run that rides it - is due this many ms after
/// the last (the pump ticks far faster than device work is worth repeating; the watchdog's beat rides the retry).
constexpr int64_t kRetryMs = 500;

/// The decision.  `ram` / `vram`: which memory the failed grow was short of (the engine's own flags after the
/// fit).  `others_hold`: another conversation holds or runs memory whose end could give room back.  `produced`:
/// the tokens the slot has produced (0: nothing of this request has streamed yet).
inline Verdict decide(Fit fit, bool ram, bool vram, Reclaim reclaim, bool others_hold, int64_t produced) {
    if (fit == Fit::Ready) return Verdict::Run;
    if (fit == Fit::Busy) return Verdict::Wait;
    if (!ram && !vram) return Verdict::EndLength;   // the slot budget: keeps its end ("length"), as 1.3.10
    if (vram) return Verdict::Wait;                 // the card's expert cache gave all it can; room can still come back
    if (reclaim != Reclaim::Exhausted) return Verdict::Wait;   // the give-way ran or is running: the window retries
    if (others_hold) return Verdict::Wait;          // another conversation's end gives its memory back
    return produced > 0 ? Verdict::Wait             // mid-answer: never ended for memory - the wait goes on, logged
                        : Verdict::EndMemory;       // nothing streamed yet: the clear error, before any output
}

}  // namespace strata::program::grow_wait
