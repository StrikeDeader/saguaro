// src/program/priority_reads_test.cpp - SAGUARO_PRIORITY_READS' read scheduling decisions (header-only, CPU): while a
// high request decodes or reads, a lower read runs in the gaps (a smaller chunk, a decode share that protects the
// high rows) and is paused keeping what it read when a high arrives; with no high, or for a high read itself, as
// today.  Pure - no device, no clock, no environment.
#include "saguaro_qfn/program/priority_reads.hpp"

#include <cstdio>

namespace pr = strata::program::priority_reads;

namespace {
int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
const pr::Cfg kDefault = {};
}  // namespace

int main() {
    using pr::Cfg;
    using pr::In;
    using pr::kHigh;
    using pr::kLow;
    using pr::kNormal;

    // no high around: every read keeps its full chunk, the plain decode share, no pause, not in a gap
    {
        const pr::Out o = pr::decide({kNormal, false, false, 2048}, kDefault);
        expect(!o.gap && !o.pause && o.chunk == 2048 && o.decode_share_scale == 1.0, "no high: a normal read as today");
        const pr::Out l = pr::decide({kLow, false, false, 2048}, kDefault);
        expect(!l.gap && l.chunk == 2048, "no high: a low read as today");
    }

    // a high is active: a lower read runs in the gaps - a smaller chunk, the high-protected decode share
    {
        const pr::Out o = pr::decide({kNormal, true, false, 2048}, kDefault);
        expect(o.gap && !o.pause, "high active: a normal read runs in a gap");
        expect(o.chunk == 1024, "a gap chunk is half the full chunk (default)");
        expect(o.decode_share_scale == 1.0, "the decode share is kept for the high rows by default");
        const pr::Out l = pr::decide({kLow, true, false, 2048}, kDefault);
        expect(l.gap && l.chunk == 1024, "a low read runs in a gap too (normal vs low keeps today's rule)");
    }

    // a high read is never gap-lowered, never paused: it IS the high
    {
        const pr::Out o = pr::decide({kHigh, true, false, 2048}, kDefault);
        expect(!o.gap && !o.pause && o.chunk == 2048 && o.decode_share_scale == 1.0, "a high read is never lowered");
        const pr::Out arrived = pr::decide({kHigh, true, true, 2048}, kDefault);
        expect(!arrived.pause, "a high read is never paused for a high arriving");
    }

    // a high arrives: a lower read in flight pauses keeping what it read (the slot-keepread cut)
    {
        const pr::Out o = pr::decide({kNormal, true, true, 2048}, kDefault);
        expect(o.pause, "a high arrival pauses a normal read");
        const pr::Out l = pr::decide({kLow, false, true, 2048}, kDefault);
        expect(l.pause, "a high arrival pauses a low read even with the high not yet decoding");
        // pause and gap are not exclusive: paused now, and would run in gaps if it goes on
        expect(o.gap, "while the high is active the read is also flagged in a gap");
    }

    // the knobs: the gap chunk scale (0 / >1 clamped), the decode-share multiplier (clamped to [0, 4])
    {
        Cfg c;
        c.gap_chunk_scale = 0.25;
        c.high_decode_share = 2.0;
        const pr::Out o = pr::decide({kNormal, true, false, 1000}, c);
        expect(o.chunk == 250, "gap chunk scale 0.25 of 1000");
        expect(o.decode_share_scale == 2.0, "decode share multiplier 2 gives the high rows a longer window");
        c.gap_chunk_scale = 0.0;   // off: no shrink (1.0)
        expect(pr::decide({kNormal, true, false, 1000}, c).chunk == 1000, "gap chunk scale <= 0: no shrink");
        c.gap_chunk_scale = 3.0;   // > 1 clamps to 1
        expect(pr::decide({kNormal, true, false, 1000}, c).chunk == 1000, "gap chunk scale > 1 clamps to full");
        c.high_decode_share = 99.0;
        expect(pr::decide({kNormal, true, false, 1000}, c).decode_share_scale == 4.0, "decode share clamps at 4");
        c.high_decode_share = -1.0;
        expect(pr::decide({kNormal, true, false, 1000}, c).decode_share_scale == 0.0, "decode share clamps at 0");
    }

    // a full chunk of one still advances by one (no zero-chunk read)
    {
        const pr::Out o = pr::decide({kNormal, true, false, 1}, kDefault);
        expect(o.chunk == 1, "a one-token chunk stays one token in a gap");
    }

    // the min share (SAGUARO_PRIORITY_LOW_MIN_SHARE): a low read never starves behind a busy high - at least the
    // floor of a full chunk every turn it runs.  Only for low; a normal read keeps the plain gap scale.
    {
        Cfg c;                       // defaults: gap_chunk_scale 0.5, low_min_share 0.25
        c.gap_chunk_scale = 0.02;    // a hard squeeze: the plain gap chunk would be 41 tokens of a 2048 chunk
        const pr::Out low = pr::decide({kLow, true, false, 2048}, c);
        expect(low.chunk == 512, "a low read is floored to 25% of the chunk when the gap scale squeezes harder");
        const pr::Out norm = pr::decide({kNormal, true, false, 2048}, c);
        expect(norm.chunk == 41, "a normal read keeps the plain gap scale (the floor is only for low)");
        c.low_min_share = 0.0;       // off: a low read's gap chunk is the plain scale, floor and all
        expect(pr::decide({kLow, true, false, 2048}, c).chunk == 41, "low_min_share 0: the floor is off");
        // the floor is at least one token, so a low read never reads nothing in its turn
        expect(pr::decide({kLow, true, false, 4}, kDefault).chunk >= 1, "a tiny chunk still advances by at least one");
    }

    // low_floor() itself: 25% of 2048, the one-token minimum, and 0 when off
    {
        Cfg c;
        expect(pr::low_floor(2048, c) == 512, "low_floor default: 25% of 2048");
        expect(pr::low_floor(1, c) == 1, "low_floor never drops below one token");
        c.low_min_share = 0.0;
        expect(pr::low_floor(2048, c) == 0, "low_floor 0 when the rule is off");
    }

    // the knob-misuse edges (review F4): a gap chunk never rounds down to zero, and the min-share floor never
    // rises above a full chunk (a share > 1 is read as "just read what you had", never more)
    {
        Cfg c;
        c.gap_chunk_scale = 0.02;                        // 0.02 x 10 rounds to 0 without the guard
        expect(pr::decide({kNormal, true, false, 10}, c).chunk == 1, "a tiny gap chunk is one token, not zero");
        c.low_min_share = 0.0;                           // floor off: low takes the plain scale - same floor of one
        expect(pr::decide({kLow, true, false, 10}, c).chunk == 1, "and so does a low read with the floor off");
        expect(pr::decide({kNormal, true, false, 0}, c).chunk == 0, "nothing to read stays nothing to read");
        c.low_min_share = 4.0;                           // a share above 1: the floor caps at the whole chunk
        expect(pr::low_floor(2048, c) == 2048, "low_min_share > 1: the floor caps at the full chunk");
        expect(pr::low_floor(0, c) == 0, "no chunk to read: no floor on top of it");
        expect(pr::decide({kLow, true, false, 100}, c).chunk == 100, "a low read never reads past its full chunk");
    }

    if (fails == 0) std::printf("priority_reads_test: ok\n");
    return fails == 0 ? 0 : 1;
}
