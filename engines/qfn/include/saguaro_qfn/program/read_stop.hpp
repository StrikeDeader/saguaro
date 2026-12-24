// include/saguaro_qfn/program/read_stop.hpp - how a prompt read into a batch slot (SAGUARO_SLOT_ADMIT, generate.cpp's
// adm_read) ends when a BSTOP reaches it: the rules of SPEC LIFE-5 (READING <-> YIELDED at a chunk or layer
// boundary, keeping what it read), header-only so a host test can hold them.
//
// A BSTOP for a read in progress (a priority cut, or a client that left) ends the run at the next chunk boundary
// through the same hook a give-way to a shorter admission uses (Prefill::stop_at_chunk): the run returns true once
// every stage has read the tokens before that chunk, and its stopped_at() says how many - the slot's sessions sit
// exactly there, so the slot keeps every token read (keep_stopped_read).  It is never a "cancelled" run
// (Prefill::should_stop): that ends the run without saying where, and the keep could then only fall back to a
// checkpoint at or below the run's START - for a fresh read of one long message that is nothing at all (the
// layer-pause-reuse-zero card run, 12-18: paused at 28,672 of 48,061, resumed with 0 reused).
#pragma once

#include <cstdint>

namespace strata::program::read_stop {

/// Prefill::stop_at_chunk for a read into a slot: a BSTOP and a give-way both end the run at a chunk boundary.
inline bool at_chunk(bool stop, bool give_way) { return stop || give_way; }

/// Before a run of the read's pieces (to the message checkpoint, the turn checkpoint, the end): a BSTOP already
/// taken starts none - the read stands where its last run ended (Prefill only asks stop_at_chunk before a run's
/// SECOND chunk).
inline bool before_run(bool stop) { return stop; }

/// Where a run [a, z) left the read: z, or a + the tokens before the chunk it stopped at (Prefill::stopped_at(),
/// -1 when it read them all).
inline int64_t run_end(int64_t a, int64_t z, int64_t stopped_at) { return stopped_at >= 0 ? a + stopped_at : z; }

enum class End { finished, gave_way, stopped, failed };

/// How the read ended: `read_ok` the read's thread returned true, `paused` a run ended at a chunk boundary,
/// `stop` a BSTOP reached it (before or after its last chunk was launched).  A stop that lands after the last
/// chunk was launched finds the read complete: that is a stop too (the slot is not admitted to decode for a
/// request that has gone - it keeps the whole read for the one that comes back).
inline End end_of(bool read_ok, bool paused, bool stop) {
    if (!read_ok) return End::failed;
    if (stop) return End::stopped;
    return paused ? End::gave_way : End::finished;
}

/// The tokens a stopped read keeps in its slot (`at`: where its runs left it, of an `n`-token prompt): all of
/// them, but never the prompt's last token (it goes through the slot's first window), never a picture read and
/// never a tainted slot (keep_stopped_read's own refusals); 0 keeps nothing.
inline int64_t kept(int64_t at, int64_t n, bool img, bool tainted) {
    if (img || tainted || at <= 0 || at > n - 1) return 0;
    return at;
}

}  // namespace strata::program::read_stop
