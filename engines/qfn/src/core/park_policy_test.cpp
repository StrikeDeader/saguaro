// @rule LIFE-10
// @rule LIFE-11
// The parked conversations' release policy (include/saguaro_qfn/core/park_policy.hpp): the order entries leave in under
// a shrinking budget, memory pressure and the idle limit, and what happens to one that is not on disk yet.
#include "saguaro_qfn/core/park_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <sstream>

using namespace strata::core::park;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr uint64_t G = 1ull << 30;
Entry entry(uint64_t serial, uint64_t gib, bool on_disk, double idle = 100.0, bool keep = false,
            bool paused = false) {
    return {serial, gib * G, gib * 80000, idle, on_disk, keep, paused};
}
std::string said(const std::vector<Action>& a) {
    std::string s;
    for (const Action& x : a)
        s += std::to_string(x.serial) + (x.what == Do::drop ? "d" : x.what == Do::write_drop ? "w"
                                        : x.what == Do::write ? "q" : "u") + ":" + why_name(x.why) + " ";
    return s;
}
}  // namespace

int main() {
    {   // the default floor: 16 GiB, at most an eighth of the host (12-01: a fixed 16 GiB emptied a 32 GB box's RAM tier)
        const uint64_t g = 1ull << 30;
        check(default_free_floor(0) == 16 * g && default_free_floor(251 * g) == 16 * g, "the floor stays 16 GiB on a big host");
        check(default_free_floor(32 * g) == 4 * g && default_free_floor(96 * g) == 12 * g, "an eighth of a small host's RAM");
        Limits l; l.free_bytes = default_free_floor(32 * g);
        Memory m; m.available = (uint64_t) (6.9 * g);
        check(pressure_need(m, l) == 0, "6.9 GiB free on a 32 GB host is not pressure");
    }
    Limits lim;   // the defaults: 16 GiB free floor, 2.5 GiB hard floor, PSI 10, no idle limit
    lim.pool_bytes = 100 * G;
    const Memory calm{64 * G, 0.0};
    // oldest first: 1 (4 GiB, on disk), 2 (12 GiB, not), 3 (5 GiB, on disk), 4 (3 GiB, not)
    const std::vector<Entry> four{entry(1, 4, true), entry(2, 12, false), entry(3, 5, true), entry(4, 3, false)};
    const uint64_t parked = 24 * G;

    check(budget(lim, 10 * G) == 90 * G && budget(lim, 100 * G) == 0 && budget(lim, 130 * G) == 0,
          "the budget is the pool less the live K/V, never negative");
    check(plan(four, parked, 90 * G, 0, calm, lim, true, true).empty(), "room and calm memory: everything stays");
    {
        Limits old = lim;
        old.idle_s = 0;
        std::vector<Entry> aged = four;
        for (auto& e : aged) e.idle_s = 86400.0 * 30;
        check(plan(aged, parked, 90 * G, 0, calm, old, true, true).empty(), "no idle limit: a month idle still stays");
    }
    // live demand: the live K/V grew, the budget is 3 GiB under what is parked
    check(said(plan(four, parked, 21 * G, 0, calm, lim, true, true)) == "1d:budget ", "live demand takes the oldest entry on disk");
    check(said(plan(four, parked, 18 * G, 0, calm, lim, true, true)) == "1d:budget 3d:budget ", "then the next one on disk, not the older unwritten one");
    check(said(plan(four, parked, 14 * G, 0, calm, lim, true, true)) == "1d:budget 3d:budget 2w:budget ",
          "past those: the oldest unwritten one is written now and freed when its write ends");
    check(said(plan(four, parked, 0, 0, calm, lim, true, true)) == "1d:budget 3d:budget 2w:budget 4w:budget ",
          "the live K/V fills the pool: every entry leaves, none unwritten");
    check(said(plan(four, parked, 14 * G, 0, calm, lim, false, true)) == "1d:budget 3d:budget 2u:budget ",
          "without a session folder the budget still holds (dropped, as the cache always did)");

    // memory pressure: 9 GiB available under the 16 GiB floor asks for 7 + 2 back
    const Memory low{9 * G, 0.0};
    check(pressure_need(low, lim) == 9 * G && pressure_need(calm, lim) == 0, "pressure asks back the shortfall and an eighth");
    check(said(plan(four, parked, 90 * G, 0, low, lim, true, true)) == "1d:pressure 3d:pressure ", "pressure: entries on disk go first, oldest first");
    const Memory lower{4 * G, 0.0};   // asks 14 GiB: the two on disk (9) are not enough
    check(said(plan(four, parked, 90 * G, 0, lower, lim, true, true)) == "1d:pressure 3d:pressure 2w:pressure ",
          "then unwritten ones are written at once, not dropped");
    check(said(plan(four, parked, 90 * G, 12 * G, lower, lim, true, true)) == "1d:pressure ",
          "RAM already on its way back (writes running) counts: no second round for the same shortfall");
    check(plan(four, parked, 90 * G, 20 * G, lower, lim, true, true).empty(), "nothing more while enough is on its way");
    const Memory dire{1 * G, 0.0};    // under the hard floor
    check(severe(dire, lim) && !severe(lower, lim), "the hard floor is --conversation-cache-min-free-mib");
    check(said(plan(four, parked, 90 * G, 0, dire, lim, true, true)) == "1d:pressure 3d:pressure 2u:unsaved ",
          "under the hard floor an unwritten entry is dropped unsaved (17 GiB asked: 9 on disk, then the oldest unwritten)");
    check(said(plan({entry(7, 2, false, 5, true), entry(8, 2, true, 5, true)}, 4 * G, 0, 0, dire, lim, true, true)).empty(),
          "a pinned shared prefix is never released");
    check(plan(four, parked, 90 * G, 0, Memory{}, lim, true, true).empty(), "unknown memory telemetry releases nothing");
    {
        Limits off = lim;
        off.free_bytes = 0;
        check(plan(four, parked, 90 * G, 0, low, off, true, true).empty(), "SAGUARO_PARK_FREE_MIB=0 turns the floor off");
    }
    // PLAN-p124a (mortar, 2026-11-25): the resident RAM mode pins 68 GiB of experts + the K/V pool and the host is
    // wide open - the reading counts our own tier as used, and the old rule dropped every park seconds after it
    // landed while `free` showed 81 GB.  The engine's own pinned RAM is credited for the release decision.
    Memory mortar{8 * G, 0.0};           // what the sampler reads with the 68 GiB charged against the limit
    mortar.own_pinned = 68 * G;          // the tier + pool: ours, and no release gives them back
    check(pressure_need(mortar, lim) == 0, "the engine's own pinned RAM is credited: 8 GiB free of a 96 GB host is not pressure");
    check(plan(four, parked, 90 * G, 0, mortar, lim, true, true).empty(), "mortar's figures: the parks stay, nothing is released");
    {
        Memory raw = mortar;
        raw.own_pinned = 0;   // the old reading, or an engine pinning nothing of its own
        check(pressure_need(raw, lim) == 10 * G && !plan(four, parked, 90 * G, 0, raw, lim, true, true).empty(),
              "without the credit the same 8 GiB under the 16 GiB floor is still pressure (8 + an eighth asked)");
    }
    {
        // the credit stops at the hard floor (review F1): the old check only asserted `severe` and never called
        // plan(), while the credited pressure_need kept `pressed` false forever and no release ever ran
        Memory deep = mortar;
        deep.available = 1 * G;   // the host genuinely full: under the hard floor the raw reading decides
        check(pressure_need(deep, lim) == 17 * G && severe(deep, lim),
              "a raw 1 GiB under the hard floor asks the raw shortfall back (16 - 1 + an eighth): the credit does not silence it");
        check(said(plan(four, parked, 90 * G, 0, deep, lim, true, true)) == "1d:pressure 3d:pressure 2u:unsaved ",
              "and plan() releases at raw 1 GiB with 68 GiB pinned: on disk first, the unwritten one dropped unsaved");
        Memory above = mortar;
        above.available = 3 * G;   // back above the hard floor: the credit works again
        check(pressure_need(above, lim) == 0 && !severe(above, lim) &&
              plan(four, parked, 90 * G, 0, above, lim, true, true).empty(),
              "1 GiB over the hard floor is the resident mode working again, not pressure");
    }
    // PLAN-p124x: swap in use above the bar voids the credit - the mortar box ran 2-5 GiB of swap behind a
    // credited-calm reading while the releases did nothing (report 1.4), so "the kernel already moved working
    // pages to disk" is what the parks must answer to, however much the engine itself pins.
    {
        check(lim.swap_bytes == 256ull << 20,
              "the swap bar is 256 MiB: above a calm box's residual dust, under every mortar storm (392 MiB+)");
        check(!swap_high(mortar, lim), "no swap reading: only the floor rules decide, as before");
        Memory dust = mortar;
        dust.swap_used = 64ull << 20;   // residual swap under the bar: idle daemons paged out once
        check(!swap_high(dust, lim) && pressure_need(dust, lim) == 0 &&
              plan(four, parked, 90 * G, 0, dust, lim, true, true).empty(),
              "64 MiB of residual swap is dust: the credit holds and the parks stay");
        Memory edge = dust;
        edge.swap_used = lim.swap_bytes;
        check(!swap_high(edge, lim), "swap exactly at the bar is not above it");
        Memory storm = mortar;
        storm.swap_used = 2 * G;   // the mortar shape
        check(swap_high(storm, lim), "swap above the bar: the host is out of RAM, the pinned tier gives no calm");
        check(pressure_need(storm, lim) == 10 * G,
              "the raw reading decides again: the same 8 GiB under the 16 GiB floor asks 8 + an eighth back");
        check(said(plan(four, parked, 90 * G, 0, storm, lim, true, true)) == "1d:pressure 3d:pressure 2w:pressure ",
              "68 GiB pinned and 2 GiB in swap: on disk first, then written - the parks give back before the storm");
        Limits off = lim;
        off.swap_bytes = 0;   // SAGUARO_PARK_SWAP_MIB=0
        check(!swap_high(storm, off) && pressure_need(storm, off) == 0 &&
              plan(four, parked, 90 * G, 0, storm, off, true, true).empty(),
              "the swap rule is off when its env says 0: exactly the P124a behaviour");
    }
    // memory stalls with RAM above the floor: one entry a round, only when the caller says a round is due
    const Memory stalled{40 * G, 23.5};
    check(said(plan(four, parked, 90 * G, 0, stalled, lim, true, true)) == "1d:pressure ", "memory stalls: the oldest entry on disk");
    check(plan(four, parked, 90 * G, 0, stalled, lim, true, false).empty(), "not again before the next round is due");
    check(said(plan({entry(2, 12, false)}, 12 * G, 90 * G, 0, stalled, lim, true, true)) == "2w:pressure ", "stalls and nothing on disk: written, then freed");
    {
        Limits off = lim;
        off.psi = 0;
        check(plan(four, parked, 90 * G, 0, stalled, off, true, true).empty(), "SAGUARO_PARK_PSI=0 ignores stalls");
        check(plan(four, parked, 90 * G, 0, Memory{40 * G, std::nullopt}, lim, true, true).empty(), "a kernel without PSI: no stalls");
    }
    // the idle limit (off unless set): only what its limit names, written first when not on disk
    {
        Limits idle = lim;
        idle.idle_s = 1800;
        const std::vector<Entry> e{entry(1, 4, true, 1830), entry(2, 12, false, 2000), entry(3, 5, true, 60), entry(4, 3, false, 60)};
        check(said(plan(e, parked, 90 * G, 0, calm, idle, true, true)) == "1d:idle 2w:idle ", "idle past the limit: dropped if on disk, else written first");
        check(said(plan(e, parked, 90 * G, 0, calm, idle, false, true)) == "1d:idle ", "never the only copy: without a folder an unwritten idle entry stays");
        check(said(plan(e, parked, 21 * G, 0, calm, idle, true, true)) == "1d:budget 2w:idle ", "one action an entry");
    }
    // P125x (mortar card run 2026-11-28, lost_read.sh): a conversation parked WITH a prompt read paused between
    // two layers has no file that could carry it - the format holds no pause rows, and its cells past the pause
    // are written for the lower layers alone. Such an entry never counts as on disk (an OLDER file of the same
    // conversation is not newer than the pause: the run dropped the 70,400-token paused park beside the stale
    // 42,240-token file whose deepest checkpoint matched), is never written, and leaves only unsaved - under
    // the hard floor, or past the idle limit where nobody came back for the read.
    {
        const std::vector<Entry> one{entry(9, 2, false, 100.0, false, true)};
        check(plan(one, 2 * G, 90 * G, 0, calm, lim, true, true).empty(),
              "room and calm: a paused park stays, nothing is released");
        check(plan(one, 2 * G, 0, 0, calm, lim, true, true).empty(),
              "the live K/V filling the pool does not drop a paused read: its request resumes within seconds");
        check(plan(one, 2 * G, 90 * G, 0, low, lim, true, true).empty(),
              "ordinary pressure waits for the paused park too (mortar released its parks at 10 GiB free)");
        check(said(plan(one, 2 * G, 90 * G, 0, dire, lim, true, true)) == "9u:unsaved ",
              "the hard floor is the exception: a paused park leaves UNSAVED, a file could not hold it");
        const std::vector<Entry> stale{entry(10, 2, true, 100.0, false, true)};   // an older file of the same conversation
        check(plan(stale, 2 * G, 90 * G, 0, low, lim, true, true).empty(),
              "the stale file of the same conversation does not make a paused image droppable");
        check(said(plan(stale, 2 * G, 90 * G, 0, dire, lim, true, true)) == "10u:unsaved ",
              "hard floor with the stale file present: still unsaved - that file holds neither its pause nor its rows");
        {
            Limits idle = lim;
            idle.idle_s = 1800;
            const std::vector<Entry> aged{entry(9, 2, false, 2000.0, false, true)};
            check(said(plan(aged, 2 * G, 90 * G, 0, calm, idle, true, true)) == "9u:idle ",
                  "idle past the limit (nobody came back for the read): unsaved, never written");
            check(said(plan(aged, 2 * G, 90 * G, 0, calm, idle, false, true)) == "9u:idle ",
                  "idle with no folder either: it leaves unsaved, the conversation's next turn reads its prompt again");
        }
    }
    // PLAN-p124a2: adopting the turn save's host capture instead of copying the K/V a second time. Only the
    // conjunction adopts: a live whole capture, one stage, nothing retained over it, nothing run since, the same
    // tokens, no images. The mortar case: every one of the six true, and every single one of them false refuses.
    check(adopt_turn_capture(true, true, true, true, true, true),
          "a whole capture the park follows: the park adopts it, no second copy");
    check(!adopt_turn_capture(false, true, true, true, true, true), "no capture alive (its file write ended): capture normally");
    check(!adopt_turn_capture(true, false, true, true, true, true), "a layer split parks per stage: capture normally");
    check(!adopt_turn_capture(true, true, false, true, true, true), "the retained K/V is the source already: it keeps its prefix");
    check(!adopt_turn_capture(true, true, true, false, true, true), "a request ran since the capture: the session is no longer those bytes");
    check(!adopt_turn_capture(true, true, true, true, false, true), "another conversation, or more tokens: the ids say no");
    check(!adopt_turn_capture(true, true, true, true, true, false), "images on either side: the capture is not compared against them");
    // PLAN-p124a2 (manager review 2026-11-26): the RUNNING STATE is reused on these five terms alone - the retained
    // K/V is the sixth adoption term only. Where adoption refuses for retention (or later, for a part that will not
    // alias), the park still takes the capture's host copy of the running state instead of the device copy.
    check(reuse_turn_state(true, true, true, true, true), "the capture's host running state stands in, retained K/V or not");
    check(!reuse_turn_state(false, true, true, true, true), "no capture held: the park copies the running state itself");
    check(!reuse_turn_state(true, false, true, true, true), "a layer split: each stage's running state is its own");
    check(!reuse_turn_state(true, true, false, true, true), "a request ran since the capture: its bytes are stale");
    check(!reuse_turn_state(true, true, true, false, true), "other tokens: the host copy is not this conversation's");
    check(!reuse_turn_state(true, true, true, true, false), "images: the capture is not compared against them");
    check(!adopt_turn_capture(true, true, false, true, true, true) && reuse_turn_state(true, true, true, true, true),
          "retained K/V: no whole adoption, but the running state reuse still holds (the slow park's shape)");
    // PLAN-p125k: what the NARROWED park/restore wait waits for. Streams are int tags here - the wait-set is
    // the tested decision; conversation_copy.hpp `narrow_sync` waits for exactly these plus this thread's
    // private copy stream, so a park or a restore waits for its own bytes and no other conversation's
    // queued work. The order the copy paths keep around this wait: every park copy lands (source cells are
    // not reused before the copy read them) and every restore copy lands (restored cells are not read
    // before their bytes) - both before the function returns, whatever the wait set selects.
    {
        using Scope = std::vector<std::pair<int, int>>;   // (device, stream tag)
        const Scope own{{0, 10}, {1, 20}, {0, 11}};       // two of this conversation's streams on card 0, one on card 1
        const auto d0 = wait_streams(own, 0);
        check(d0.size() == 2 && d0[0] == 10 && d0[1] == 11,
              "on card 0 the narrowed wait is this conversation's two streams on THAT card, in scope order");
        const auto d1 = wait_streams(own, 1);
        check(d1.size() == 1 && d1[0] == 20,
              "on the other card only its own stream - waiting a card-0 stream from card 1 would wait the wrong device");
        const auto d9 = wait_streams(own, 9);
        check(d9.empty(),
              "a card whose turn the wait runs on with no stream of this conversation queued: the wait narrows to its own copy stream alone");
        const Scope none{};
        check(wait_streams(none, 0).empty() && wait_streams(none, 9).empty(),
              "an empty scope selects no stream at all: the caller keeps the whole-device sync (narrowing is the caller's term, not this filter's)");
        const Scope solo{{0, 7}};   // the gated shape: the main conversation, one card, its session stream alone
        check(wait_streams(solo, 0).size() == 1 && wait_streams(solo, 0)[0] == 7,
              "the single-card main conversation: its own streams are the whole producer set");
        // the wait's coverage, on fake streams: a scope-set wait covers a queued copy iff its stream is in
        // the device's set (plus this thread's copy stream, which covers the copies themselves); without a
        // scope the sync stays the whole-device one and covers everything - the over-wide wait of before.
        auto wait_covers = [](bool scope_set, const Scope& scope, int dev, int s) {
            if (!scope_set) return true;   // no scope: cudaDeviceSynchronize waits for every stream, as before
            const auto w = wait_streams(scope, dev);
            return std::find(w.begin(), w.end(), s) != w.end();
        };
        check(wait_covers(false, own, 0, 99), "no scope: the unrelated stream 99 is (over-)waited, the pre-P125k sync");
        check(!wait_covers(true, own, 0, 99), "with the scope: a busy conversation's queued work (99) is NOT waited - the fix");
        check(wait_covers(true, own, 0, 10) && wait_covers(true, own, 0, 11),
              "this conversation's queued work on its card-0 streams IS waited: no source cell is reused before its copy read it, no restored cell read before its bytes landed");
        check(!wait_covers(true, own, 0, 20) && wait_covers(true, own, 1, 20),
              "a stream of the other device is waited on that device's turn, never from here (the wrong-device stream wait)");
    }
    {
        std::istringstream psi("some avg10=12.34 avg60=3.00 avg300=1.00 total=123\nfull avg10=1.00 avg60=0.5 avg300=0.1 total=9\n");
        const auto v = psi_some10(psi);
        check(v && *v > 12.33 && *v < 12.35, "PSI: some avg10");
        std::istringstream none("full avg10=1.00\n"), bad("some total=5\n");
        check(!psi_some10(none) && !psi_some10(bad), "PSI: a file without the figure is unknown");
    }
    {   // rocm-pressure-swap: the swap-out signal and the host give order's ask
        Limits l;
        l.free_bytes = 11743ull << 20;   // mortar's floor (91.7 GiB / 8)
        Memory m;
        m.available = 52 * G;            // CB2: 52.3 GB available while 13 GB went to swap
        m.own_pinned = 25 * G;
        check(pressure_need(m, l) == 0, "a roomy host with no other signal: no pressure");
        m.swapping_out = true;
        check(pressure_need(m, l) == 0, "swapping out alone does not invent a floor shortfall (the monitor asks the bytes)");
        m.extra_need = 3 * G;
        check(pressure_need(m, l) == 3 * G, "the host give order's ask reaches the parks as pressure");
        const std::vector<Entry> es{entry(1, 2, true), entry(2, 2, false), entry(3, 2, true)};
        Limits keep = l;
        keep.keep_unsaved = true;
        check(said(plan(es, 6 * G, 21 * G, 0, m, keep, true, false)) == "1d:pressure 3d:pressure ",
              "the ask releases written entries first, oldest first; the unwritten one stays (it was covered)");
        m.extra_need = 5 * G;
        check(said(plan(es, 6 * G, 21 * G, 0, m, keep, true, false)) == "1d:pressure 3d:pressure 2q:pressure ",
              "a bigger ask writes the unwritten one (keep_unsaved: written, never dropped unsaved)");
        // the credit: off while swapping out (its premise - nobody's pages are pushed out - just failed)
        Memory tight;
        tight.available = 8 * G;
        tight.own_pinned = 25 * G;
        check(pressure_need(tight, l) == 0, "8 GiB free, 25 GiB of our pinned credited: calm by the credit");
        tight.swapping_out = true;
        check(pressure_need(tight, l) > 0, "the same host swapping out: the credit is off and the floor asks");
        Memory unknown;
        unknown.extra_need = 1 * G;
        check(pressure_need(unknown, l) == 1 * G, "no RAM reading: the give order's ask still stands");
    }
    std::printf("park_policy_test: %d checks passed\n", checks);
    return 0;
}
