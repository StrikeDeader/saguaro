// include/saguaro_qfn/program/read_turns.hpp - turns between a prompt read and the answers, where the two cannot run at the
// same time (adm_serial: the Mac, a staged expert source; generate.cpp's adm_run / adm_read).
//
// Without turns the slots wait for the whole read: a short question asked during a 45K read was read at once, then
// waited 58 s for its first token (M2 Max, 12-23), and an answer already running stops for as long.  With them the read
// stops at a chunk's end once it has had its turn while a slot decodes (the give-way hook, Prefill::stop_at_chunk), the
// slots decode for a turn, and the read goes on from its slot.  A read with no slot decoding is never stopped.
// Header-only, so a host test holds the rules.
#pragma once

#include <algorithm>
#include <cstdlib>

namespace strata::program::read_turns {

inline constexpr double kReadMs = 2000.0;     ///< a read runs at least this long before it stops for the answers
inline constexpr double kAnswerMs = 10000.0;  ///< the most the answers get between two chunks of the read
inline constexpr double kIdleMs = 50.0;       ///< with kIdleLooks: no window or draft under way for so long ...
inline constexpr int kIdleLooks = 8;          ///< ... and at so many looks in a row (one slow step is not idleness)

/// SAGUARO_READ_TURNS: on only when set and nonzero (off until measured).
inline bool on(const char* e) { return e != nullptr && std::atoi(e) != 0; }

/// Whether a read takes turns: the switch, a setup whose slots wait for reads, and a plain text read (a picture's read
/// owns the position table until it ends, a vector-off request the engine).
inline bool applies(bool switch_on, bool serial, bool img, bool reserved) {
    return switch_on && serial && !img && !reserved;
}

/// Whether the read stops at its next chunk for the answers (`run_ms`: since this leg of it started).
inline bool read_gives_way(bool applies, bool decoding, double run_ms) {
    return applies && decoding && run_ms >= kReadMs;
}

/// How long the slots decode before the paused read goes on.  An answer that has just been admitted (`fresh`) gets the
/// whole budget, so a short one ends in it; the others as long as the read's last leg took.  `used_ms`: what the answers
/// had since the read last ran - questions that keep coming cannot hold it for ever.
inline double answer_ms(bool fresh, double read_leg_ms, double used_ms) {
    const double turn = fresh ? kAnswerMs : std::min(read_leg_ms, kAnswerMs);
    return std::max(0.0, std::min(turn, kAnswerMs - used_ms));
}

/// Whether a new answer still has its long turn to come after one of `ms`: the budget had cut that one short.
inline bool still_fresh(bool fresh, double ms) { return fresh && ms < kAnswerMs; }

/// The slots cannot decode now (each held for room, say): their turn ends early.
inline bool stuck(int idle_looks, double idle_ms) { return idle_looks >= kIdleLooks && idle_ms >= kIdleMs; }

}  // namespace strata::program::read_turns
