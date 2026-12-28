// include/saguaro_qfn/program/read_turns.hpp - turns between a prompt read and the answers, where the two cannot run at the
// same time (adm_serial: the Mac, a staged expert source; generate.cpp's adm_run / adm_read).
//
// Without turns the slots wait for the whole read: a short question asked during a 45K read was read at once, then
// waited 58 s for its first token (M2 Max, 12-23), and an answer already running stops for as long.  With them the read
// stops at a chunk's end once it has had its turn while a slot decodes (the give-way hook, Prefill::stop_at_chunk), the
// slots decode for a turn, and the read goes on from its slot.  A read with no slot decoding is never stopped.
// Header-only, so a host test holds the rules.
#pragma once

#include "saguaro_qfn/program/batch_read.hpp"   // beside_chunk

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata::program::read_turns {

inline constexpr double kReadMs = 2000.0;     ///< a read runs at least this long before it stops for the answers
inline constexpr double kPauseMs = 2000.0;    ///< what one chunk of such a read may take while a slot decodes
inline constexpr int64_t kChunkFloor = 1024;  ///< a smaller chunk pays the pass over the streamed experts too often
inline constexpr double kAnswerMs = 10000.0;  ///< the most the answers get between two chunks of the read
inline constexpr double kStuckReadMs = 30000.0;  ///< a read goes on so long after a turn in which no slot could decode
inline constexpr double kIdleMs = 50.0;       ///< with kIdleLooks: no window or draft under way for so long ...
inline constexpr int kIdleLooks = 8;          ///< ... and at so many looks in a row (one slow step is not idleness)

/// The default: on with CUDA (P40, experts from the file: an answer's longest pause 106.5 -> 2.7 s) and on the Mac (M2 Max,
/// a 100K read: a new short chat's first word 163-171 -> 5 s, a running answer's longest pause 174-186 -> 7.5 s), off with
/// HIP, where it is unmeasured.
constexpr bool default_on(bool hip, bool metal) { (void) metal; return !hip; }
#if defined(SAGUARO_USE_HIP) || defined(SAGUARO_HIP_GFX906)
inline constexpr bool kDefaultOn = default_on(true, false);
#elif defined(SAGUARO_GPU_METAL)
inline constexpr bool kDefaultOn = default_on(false, true);
#else
inline constexpr bool kDefaultOn = default_on(false, false);
#endif

/// SAGUARO_READ_TURNS: 1 on, 0 off, unset or empty the backend's default, and that only where the file source alone makes
/// the slots wait (`file_only`, serial_by_file_only).
inline bool on(const char* e, bool file_only, bool dflt = kDefaultOn) {
    return e == nullptr || *e == '\0' ? dflt && file_only : std::atoi(e) != 0;
}

/// Whether a read takes turns: the switch, a setup whose slots wait for reads, and a plain text read (a picture's read
/// owns the position table until it ends, a vector-off request the engine) of no high priority (prio 2 gives way to nobody).
inline bool applies(bool switch_on, bool serial, bool img, bool reserved, int prio) {
    return switch_on && serial && !img && !reserved && prio != 2;
}

/// Whether the read stops at its next chunk for the answers (`run_ms`: since this leg of it started).  `sized`: its
/// chunks are sized to kPauseMs, and one a little faster must not make the leg two of them.  `was_stuck`: no slot could
/// decode in the turn before (one waits for memory this read holds, say): it reads on, and only looks again now and then.
inline bool read_gives_way(bool applies, bool decoding, double run_ms, bool sized = false, bool was_stuck = false) {
    return applies && decoding && run_ms >= (was_stuck ? kStuckReadMs : sized ? kReadMs / 2 : kReadMs);
}

/// The read's chunk while a slot decodes: about kPauseMs at the rate its last leg had (`tokens_per_s`, 0: none yet), the
/// fixed cost of a chunk included, so the size settles where a chunk takes that long.  0: the read's own chunk.
/// After a turn in which no slot could decode as well.
inline int64_t small_chunk(bool applies, bool decoding, int64_t chunk, double tokens_per_s, bool was_stuck = false) {
    if (!applies || !decoding || was_stuck) return 0;
    const int64_t c = beside_chunk(chunk, tokens_per_s, kPauseMs, kChunkFloor) / 256 * 256;
    return c > 0 && c < chunk ? c : 0;
}

/// How long the slots decode before the paused read goes on.  An answer that has just been admitted (`fresh`) gets the
/// whole budget, so a short one ends in it; the others as long as the read's last leg took.  `waited_ms`:
/// since THIS read last ran, whatever ran meanwhile (turns, shorter reads): prompts that keep coming cannot hold it for ever.
inline double answer_ms(bool fresh, double read_leg_ms, double waited_ms) {
    const double turn = fresh ? kAnswerMs : std::min(read_leg_ms, kAnswerMs);
    return std::max(0.0, std::min(turn, kAnswerMs - waited_ms));
}

/// Whether a new answer still has its long turn to come after one of `ms`: the budget had cut that one short.  Not to the
/// microsecond: a turn that starts at once is a little under the budget too, by the time since the read gave way.
inline bool still_fresh(bool fresh, double ms) { return fresh && ms < 0.9 * kAnswerMs; }

/// The slots cannot decode now (each held for room, say): their turn ends early.
inline bool stuck(int idle_looks, double idle_ms) { return idle_looks >= kIdleLooks && idle_ms >= kIdleMs; }

}  // namespace strata::program::read_turns
