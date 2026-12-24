// include/saguaro_qfn/program/host_give_wait.hpp - hang-2111 follow-up 1: the host K/V give-way waits
// for a request the queue already holds.
//
// The 12-19 21:10 production hang (mangonel, v1.3.12): slot 2's idle 258K conversation gave way
// under SAGUARO_ELASTIC_IDLE (15.1 s of host K/V release), and the conversation's own request came
// back seconds later and had to be re-pinned from zero - 11 steps at ~69 MiB/s, 41.9 s, under two
// nvcc builds.  The give-back then the re-pin was pure waste: the conversation's re-admission is
// what needs the host room in the first place, so releasing its host K/V only buys the re-pin.
//
// The rule: while a request that will need host room right after is queued for a conversation,
// that conversation's host K/V does not give way.  The give-way picks another victim (the coldest
// holder whose re-admission is NOT queued - D-002's order, as the pick's), or waits when every
// holder's re-admission is queued (gives nothing this round; the pressure re-asks at the next tick,
// by which time the queued request is admitted and the conversation holds its host K/V
// legitimately).
//
// `queued` is the serve loop's per-slot admission state (generate.cpp's give-way lambdas): a
// queued (adm_queued), paused (adm_paused), being-read (adm_reading) or stopping (adm_stop_of)
// admission for the slot is a request that will need host room right after - the slot's re-admission
// would re-pin what the give-back releases.  (A request queued for the conversation while it sits
// in ANOTHER slot is not visible here yet - the queued admission carries no conversation identity
// before its read - the 12-19 incident's re-pin was cross-slot, slot 2 given back, slot 12 re-pinned;
// the bounded pin/release steps (kv_host_growth.hpp) make the re-pin it causes cheap in the meantime.)
//
// Pure (the idle_reclaim.hpp / vram_park_pick.hpp pattern): no device, no clock, no environment -
// the serve loop passes in what it knows and applies what comes back.  host_give_wait_test.cpp.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

// One conversation as the host K/V give-way sees it.  `busy` is the serve loop's "in use" set minus
// the admission state (active, reading, a partial read).  `holds_host` is room worth giving back
// (the slot's ring or host copy past the start - ram_reclaim's "big").  `queued` is hang-2111
// follow-up 1: a request that will need host room right after is queued for this conversation.
// `t0` is D-002's recency key (the pick's order: the coldest first).
struct HostGiveCand {
    int slot = -1;
    bool busy = false;
    bool holds_host = false;
    bool queued = false;
    double t0 = 0.0;
};

// The slot whose host K/V gives way now, or -1: wait.  A conversation whose re-admission is queued
// never gives way (hang-2111 follow-up 1 - the give-back then the re-pin was pure waste); among
// the rest the coldest (smallest t0) goes first, as vram_park_pick's order.  `keep` (the slot
// asking) is never a victim.  -1 means the give-way waits: every holder's re-admission is queued,
// or nothing holds host K/V worth giving back.
inline int host_give_pick(const std::vector<HostGiveCand>& c, int keep) {
    int j = -1;
    for (size_t b = 0; b < c.size(); ++b) {
        if ((int) b == keep || c[b].busy || !c[b].holds_host || c[b].queued) continue;
        if (j < 0 || c[b].t0 < c[j].t0) j = (int) b;
    }
    return j;
}

}  // namespace strata::program
