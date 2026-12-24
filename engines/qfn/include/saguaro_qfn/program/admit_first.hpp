// include/saguaro_qfn/program/admit_first.hpp - PLAN resume-first-1212: a returning turn's small read goes on its own.
//
// A long full read (a fresh 300K prompt beside the decoding slots) holds its admission round for its whole time:
// an admission that joins it is read after it, and a line queued behind a line the run cannot take (an old-way
// request) waits for the round however small the admission behind it is - the 12-11 21:06-21:08 log: 45 new
// tokens waited 24.6 s for a 382744-token read's round.  An admission whose new tokens are few (at most
// SAGUARO_FAST_LANE_MAX - the fast lane's size - after the deepest start the engine holds of its prompt) is read
// on its own instead: its line goes out of line when a line the run cannot take stands ahead of it, and its read
// goes through the fast lane when its slot holds the start, or through its own admission round (the restore's
// lane tail, the prompt queue's front) when the start comes from one.  The long read keeps its pieces; nothing
// of it changes.  Pure (no GPU, no environment): generate.cpp passes in what it knows.
#pragma once

#include <cstdint>

namespace strata::program::admit_first {

/// An admission of an `n`-token prompt whose deepest held start is `held` tokens reads `n - 1 - held` new tokens
/// at most: at most `lane_max` (the fast lane's size) of them, its read is small and goes on its own.  `held` is
/// the deepest start the engine holds of the prompt - the slot's own cache and checkpoints, the deepest idle
/// slot's (P125v's copy-in), a saved copy's (the RAM cache, then the folder's index).  A `held` past the prompt's
/// last token is no start (the read would be nothing), and a negative `held` none either.
inline bool small_read(int64_t n, int64_t held, int64_t lane_max) {
    return lane_max > 0 && n >= 1 && held >= 0 && held <= n - 1 && n - 1 - held <= lane_max;
}

/// The out-of-line take (the admission run's line queue, in_mu held): a queued admission's line goes ahead of the
/// lines the run cannot take when the head of the queue is one of them (`head_blocking`) and its read is small
/// (`little`).  The head waits for the run either way - it is an old-way request, which the run never takes; this
/// only keeps a small admission from waiting behind it for the whole round.
inline bool out_of_line(bool head_blocking, bool little) {   // (`small`: rpcndr.h's macro on a Windows build - #31)
    return head_blocking && little;
}

}  // namespace strata::program::admit_first