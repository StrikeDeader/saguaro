// include/saguaro_qfn/program/priority_reads.hpp - SAGUARO_PRIORITY_READS: priority-aware prompt reads (header-only, pure).
//
// The goal (P4): keep the cards full with many conversations while one high-priority chat keeps near-solo speed.
// The 8-agent test showed the per-chat drop comes mostly from prompt reads in flight, so the READ half of priority
// is this: while ANY high request is decoding or reading, a LOWER-priority prompt read (normal or low) runs only in
// the gaps - smaller chunks and a decode share that keeps the high rows' window - and is paused (keeping the part
// it has already read, the slot-keepread path) the moment a high request arrives.  normal vs low keeps today's rule
// (the FIFO's: a low read steps aside for a normal one); only a high changes how a read is scheduled.  A minimum
// share (see min_share) keeps a low read from starving behind a busy high.
//
// Pure: no GPU, no clock, no environment.  The engine reads its own SAGUARO_PRIORITY_* settings into a Cfg and the
// scheduler's per-read state into an In, and applies what decide() returns.  With SAGUARO_PRIORITY_READS off the
// engine never calls decide() and every read keeps the chunk and decode share it always used.
#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::program::priority_reads {

/// A request's queue level, matching serve/server.py (PRIORITY_LOW 0 / NORMAL 1 / HIGH 2).
enum Level { kLow = 0, kNormal = 1, kHigh = 2 };

/// The knobs (the engine reads the environment into these; the defaults are the documented ones).
struct Cfg {
    double gap_chunk_scale = 0.5;   ///< SAGUARO_PRIORITY_READ_CHUNK: the fraction of a full chunk a lower read takes in a gap (<= 0: 1, no shrink; > 1 clamps to 1)
    double high_decode_share = 1.0; ///< SAGUARO_PRIORITY_READ_DECODE_SHARE: the multiplier on the slots' decode share while a high runs (> 1 gives the high rows a longer window; clamped to [0, 4])
    double low_min_share = 0.25;    ///< SAGUARO_PRIORITY_LOW_MIN_SHARE: the least fraction of a full chunk a low read still advances by while a high is active, so it never starves (0: off - a low read's gap chunk is the plain gap_chunk_scale; > 1 reads at most a full chunk - the floor never exceeds one)
};

/// What the scheduler knows about one read at one decision point.
struct In {
    Level me = kNormal;         ///< this read's own priority
    bool high_active = false;   ///< some high request is decoding or reading right now
    bool high_arrived = false;  ///< a high request just arrived (arms the pause for a read already in flight)
    int64_t full_chunk = 0;     ///< this read's own full chunk in tokens (what it would read with no high around)
};

/// What the scheduler tells the engine to do with that read now.
struct Out {
    bool pause = false;   ///< stop the read now, keeping what it has read (a high arrived) - the slot-keepread cut
    bool gap = false;     ///< this read is running in a gap (chunk and decode share lowered), for the metrics
    int64_t chunk = 0;    ///< tokens to read in this piece (== full_chunk when nothing is lowered; 0 only when there is nothing to read - a gap read is never rounded down to zero)
    double decode_share_scale = 1.0;   ///< multiply the read's usual decode share (SAGUARO_BATCH_DECODE_SHARE) by this
};

/// The min-share floor for a low read (SAGUARO_PRIORITY_LOW_MIN_SHARE): the least tokens it advances by in one turn
/// while a high is active - at least `low_min_share` of a full chunk, never below one token so it always progresses
/// and never above a full chunk (a share > 1 is a knob slip: the read still just reads what it had), and 0 when the
/// rule is off or there is nothing to read.  A high that stays busy still slows a low read but, with the floor on,
/// never freezes it: the low read makes at least this much headroom every turn it runs.
inline int64_t low_floor(int64_t full_chunk, const Cfg& c) {
    if (c.low_min_share <= 0.0 || full_chunk <= 0) return 0;   // off, or nothing to read
    double f = c.low_min_share * (double) full_chunk;
    if (f > (double) full_chunk) f = (double) full_chunk;       // a floor is never more than the whole chunk
    if (f < 1.0) f = 1.0;                                       // a low read never reads zero tokens in its turn
    return (int64_t) (f + 0.5);
}

/// One scheduling decision for one lower-priority read.
inline Out decide(const In& s, const Cfg& c) {
    Out o;
    o.chunk = s.full_chunk;   // as today unless a high is active
    if (s.high_arrived && s.me != kHigh) o.pause = true;   // (a high arrived: give way, keeping what was read)
    if (!s.high_active || s.me == kHigh) return o;         // no high around, or this read IS the high: as today
    // a lower read runs only in the gaps: a smaller chunk and a decode share that protects the high rows
    o.gap = true;
    double scale = c.gap_chunk_scale <= 0.0 ? 1.0 : std::min(1.0, c.gap_chunk_scale);
    int64_t ch = (int64_t) ((double) s.full_chunk * scale + 0.5);
    if (s.me == kLow) {   // the minimum share: a low read advances at least the floor, so it never starves
        int64_t floor_tok = low_floor(s.full_chunk, c);
        if (ch < floor_tok) ch = floor_tok;
    }
    if (ch < 1 && s.full_chunk > 0) ch = 1;   // a gap read never rounds down to nothing (tiny scale x tiny chunk):
    //  a normal read with the plain scale, and any low read with the min-share off, would otherwise stall on it
    o.chunk = ch;
    o.decode_share_scale = std::clamp(c.high_decode_share, 0.0, 4.0);
    return o;
}

}  // namespace strata::program::priority_reads
