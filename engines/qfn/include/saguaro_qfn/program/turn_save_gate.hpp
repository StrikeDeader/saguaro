// include/saguaro_qfn/program/turn_save_gate.hpp - when a turn save's capture may run (header-only).
//
// A capture stops the serve thread, and an agent's next request often comes within a second or two of an answer
// ending: the capture is taken only once the slot has rested.  The gate is only sound if the serve loop's tick
// runs again after the rest, so the idle loop polls while a session dir has turn saves on even when no other
// idle work (elastic slots, parked conversations, the give path) would make it poll.
#pragma once

#include <chrono>

namespace strata::program::turn_save {

/// Whether `rest_s` have passed since `ended`.  `ended` at the epoch (a slot that never ended a turn) has rested.
inline bool rested_for(std::chrono::steady_clock::time_point now, std::chrono::steady_clock::time_point ended,
                       double rest_s) {
    return std::chrono::duration<double>(now - ended).count() >= rest_s;
}

/// Whether the idle loop polls (calling turn_tick every second) instead of blocking on the next line: as before
/// for idle work, and also while a session dir with turn saves on may have a capture waiting out its rest.
inline bool idle_polls(bool idle_waits, bool session_dir, bool turn_save_on) {
    return idle_waits || (session_dir && turn_save_on);
}

}  // namespace strata::program::turn_save
