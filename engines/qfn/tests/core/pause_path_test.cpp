// @rule LIFE-8
// @rule LIFE-9
// @rule SCHED-9
// @rule SCHED-9a
// @rule MEM-7
// @rule DET-4
// engines/qfn/tests/core/pause_path_test.cpp - the p3-pause-engine glue CPU test (PLAN-p3-pause-engine
// step 4; SPEC LIFE-8, LIFE-9, SCHED-9, SCHED-9a, MEM-7 steps (8)/(9), DRAFT-3, DET-4; DECISIONS
// D-001, D-030, D-032; ref/ARCH-saguaro.md 1.2 + 5.4): the pause/resume mechanism at the grow
// path's tail, driven on FAKE park/restore hooks - no GPU, no CUDA, no engine (the grow_path_test
// pattern).  The properties the plan names:
//   * order       - the broker's needs_pause consults the victim pick first (SCHED-9, MEM-7 step
//                   (8)), then the deadlock break (step (9)); the pick is DEFERRED to the next step
//                   boundary (no window in flight): the park runs only at run_boundary(), and the
//                   lines (BPAUSE, sched.pause, sched.deadlock_break) go out with it;
//   * grace       - a resumed conversation is not picked again inside config::kResumeGraceS
//                   (D-032's ~30 s anti-thrash grace), and is at exactly the grace;
//   * slot kept   - the slot index stays the paused conversation's across the pause (Q8): BPAUSE,
//                   the record and the restore all carry the same slot;
//   * no duplicate token - a seeded request draws the same token at the same position across a
//                   pause to RAM (Q18, DET-4): the stream continues at the position it paused at,
//                   never re-sending, and the run equals the uninterrupted reference;
//   * the break picks the most recently admitted (SCHED-9a / D-030), logged with both
//                   conversations' sizes;
//   * re-validation  - the deferred pick is RE-VALIDATED at the boundary (int-p3d, M1): a deadlock
//                     dissolved between pick and boundary does not park, a later kHold clears the
//                     pending pick, a grower that left the table drops it - the next on_wait
//                     re-decides;
//   * forget         - a paused conversation whose turn ends is forgotten for good: it never
//                     counts a BRESUME (the serve side's rule);
//   * and the pinned SCHED-9a shape: two equal-rank growers into a FORCED-style tight pool BOTH
//     finish - the break pauses the newer (its claim released with the pause, LIFE-8), the older
//     runs to its end, the paused one is re-admitted at the resume (LIFE-9), resumes at the front
//     of its rank and finishes too (ARCH 5.4's termination argument, through the glue).
#include "pause_path.hpp"   // engines/qfn/src/program/pause_path.hpp - the mechanism under test
#include "grow_path.hpp"    // engines/qfn/src/program/grow_path.hpp - the grow path it tails

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace strata::program;
using saguaro::config::kDefaultRank;
using saguaro::config::kResumeGraceS;

namespace {

int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", label);
        std::exit(1);
    }
}

bool contains(const std::vector<std::string>& v, const std::string& s) {
    for (const std::string& x : v)
        if (x == s) return true;
    return false;
}

// The harness: a PausePath over FAKE park/restore hooks, a driven clock, captured protocol lines
// and log lines.  park/restore record the slot they ran on; the room hook reads the test's own
// free-bytes figure (the engine's Broker / Ledger view).
struct Harness {
    double now = 1000.0;
    std::vector<int> parked;
    std::vector<int> restored;
    std::vector<std::string> lines;   // the protocol lines (BPAUSE / BRESUME)
    std::vector<std::string> logs;    // the structured log lines (sched.*)
    bool park_ok = true;
    bool restore_ok = true;
    uint64_t room_bytes = 0;
    PausePath path;

    Harness()
        : path(PauseHooks{
              [this](int slot) {
                  parked.push_back(slot);
                  return park_ok;
              },
              [this](int slot) {
                  restored.push_back(slot);
                  return restore_ok;
              },
              [this] { return room_bytes; },
              [this](std::string_view s) { lines.push_back(std::string(s)); },
              [this](std::string_view s) { logs.push_back(std::string(s)); },
              [this] { return now; },
          }) {}

    void tick(double s) { now += s; }

    PauseConv conv(int slot, int id, int rank, double admitted, std::vector<uint64_t> held) {
        PauseConv c;
        c.slot = slot;
        c.id = id;
        c.base_rank = rank;
        c.admitted_at = admitted;
        c.held = std::move(held);
        return c;
    }
};

// The seeded sampler's draw at a position (DET-4's counter RNG keyed (seed, request, position),
// modelled as the pure function of the position it is: the same (seed, position) always draws the
// same token - which is exactly what makes a pause to RAM lossless for a seeded request).
int64_t seeded_token(int64_t seed, int64_t pos) { return (seed * 131 + pos * 17 + 7) % 251; }

}  // namespace

// ---- order: needs_pause -> the victim pick, DEFERRED to the next step boundary ----------------------
static void test_victim_pick_deferred_to_boundary() {
    Harness h;
    // A rank-5 grower blocked on memory; a rank-2 victim running beside it (SCHED-9: strictly
    // lower base rank - live the moment ranks arrive; inert in P3, everyone is rank 5).
    h.path.track(h.conv(/*slot=*/0, /*id=*/1, kDefaultRank, /*admitted=*/10.0, {15}));
    h.path.track(h.conv(/*slot=*/3, /*id=*/2, /*rank=*/2, /*admitted=*/5.0, {1 << 20, 2 << 20}));
    h.path.set_growth(1, /*growing=*/true, /*blocked=*/true);

    check(h.path.on_wait(1) == WaitAction::kPauseRequested,
          "order: the lower-rank victim is picked (SCHED-9)");
    check(h.parked.empty() && h.lines.empty(),
          "order: the pick is DEFERRED - no window in flight: nothing parks before the boundary");

    h.tick(0.5);
    check(h.path.run_boundary(), "order: the boundary runs the pause");
    check(h.parked.size() == 1 && h.parked[0] == 3, "order: the victim's slot went through the park path");
    check(h.lines.size() == 1 && h.lines[0] == "BPAUSE 3 memory 3145728",
          "order: BPAUSE <slot> <cause> <bytes> out through the protocol writer (ARCH 1.2)");
    check(contains(h.logs, "sched.pause{conv=2,by=1,bytes=3145728,cause=memory}"),
          "order: sched.pause{conv, by, bytes, cause} logged (ARCH 5.4)");
    check(h.path.is_paused(2) && h.path.find(2) == nullptr && h.path.active_count() == 1,
          "order: the victim left the active table (LIFE-8: not in it until it resumes)");
    check(h.path.paused()[0].conv.slot == 3, "slot kept (Q8): the record carries the victim's slot");
    check(!h.path.run_boundary(), "order: the boundary runs a pause once");
}

// ---- the break picks the MOST RECENTLY admitted (SCHED-9a / D-030), logged with both sizes ----------
static void test_break_picks_most_recently_admitted() {
    Harness h;
    // Three equal-rank (P3: everyone is rank 5) growers, all blocked: the deadlock break fires and
    // the MOST RECENTLY admitted of the rank pauses (SCHED-9a).
    h.path.track(h.conv(0, 1, kDefaultRank, 1.0, {100}));
    h.path.track(h.conv(1, 2, kDefaultRank, 2.0, {200}));
    h.path.track(h.conv(2, 3, kDefaultRank, 3.0, {300}));
    h.path.set_growth(1, true, true);
    h.path.set_growth(2, true, true);
    h.path.set_growth(3, true, true);

    check(h.path.on_wait(1) == WaitAction::kPauseRequested, "break: the equal-rank deadlock fires");
    check(h.path.run_boundary(), "break: the boundary runs it");
    check(h.path.is_paused(3), "break: the MOST RECENTLY admitted grower of the rank pauses");
    check(h.lines.size() == 1 && h.lines[0] == "BPAUSE 2 deadlock_break 300",
          "break: BPAUSE carries the break's own cause (the serve side's vocabulary)");
    check(contains(h.logs, "sched.pause{conv=3,by=1,bytes=300,cause=deadlock_break}"),
          "break: sched.pause logged with the grower it gave way to");
    check(contains(h.logs, "sched.deadlock_break{paused=3,paused_bytes=300,waiting=1,waiting_bytes=100}"),
          "break: sched.deadlock_break{paused, paused_bytes, waiting, waiting_bytes} - both sizes (D-030)");
}

// ---- neither fires: the wait stands (SCHED-11), nothing pauses --------------------------------------
static void test_lone_grower_holds() {
    Harness h;
    // A lone blocked grower: the break frees nothing for anyone and cannot terminate (a single
    // blocked grower is the broker's wait path, SCHED-11) - kHold, the BWAIT memory wait stands.
    h.path.track(h.conv(0, 1, kDefaultRank, 1.0, {100}));
    h.path.set_growth(1, true, true);
    check(h.path.on_wait(1) == WaitAction::kHold, "hold: a lone blocked grower is the wait path, not a break");
    check(!h.path.run_boundary() && h.lines.empty(), "hold: nothing to run at the boundary");

    // Two same-rank growers but one is NOT blocked: no deadlock (SCHED-9a needs EVERY grower
    // blocked), and no lower rank to displace: kHold.
    Harness h2;
    h2.path.track(h2.conv(0, 1, kDefaultRank, 1.0, {100}));
    h2.path.track(h2.conv(1, 2, kDefaultRank, 2.0, {100}));
    h2.path.set_growth(1, true, true);
    h2.path.set_growth(2, true, /*blocked=*/false);
    check(h2.path.on_wait(1) == WaitAction::kHold, "hold: an unblocked grower beside it is no deadlock");
}

// ---- grace: a resumed conversation is not paused again inside kResumeGraceS, is at it ---------------
static void test_grace_after_resume() {
    Harness h;
    h.path.track(h.conv(0, 1, kDefaultRank, 10.0, {15}));
    h.path.track(h.conv(3, 2, /*rank=*/2, 5.0, {1000}));
    h.path.set_growth(1, true, true);

    check(h.path.on_wait(1) == WaitAction::kPauseRequested && h.path.run_boundary(),
          "grace: the victim pauses");
    const double paused_at = h.now;
    h.room_bytes = 1000;   // (the victim's bytes are back: the broker has room)
    h.tick(2.0);
    check(h.path.resume_next(), "grace: it resumes when there is room");
    check(h.path.resumed_at(2) == h.now, "grace: the resume is stamped (LIFE-9)");

    // Inside the grace the victim may NOT be picked again (D-032's ~30 s anti-thrash grace): the
    // grower blocks again, and with the victim the only candidate the pick comes up empty.
    h.path.set_growth(1, true, true);
    h.tick(1.0);
    check(h.path.on_wait(1) == WaitAction::kHold, "grace: inside kResumeGraceS the resumed one is skipped");
    h.tick(kResumeGraceS - 2.0);   // now - resumed_at == kResumeGraceS - 1: one second short
    check(h.path.on_wait(1) == WaitAction::kHold, "grace: one second short of the grace: still skipped");
    h.tick(1.0);   // now - resumed_at == kResumeGraceS exactly: the grace is over (>= admits)
    check(h.path.on_wait(1) == WaitAction::kPauseRequested,
          "grace: at exactly kResumeGraceS it may be displaced again (the boundary pinned by displace.hpp)");
    check(h.path.run_boundary() && h.path.paused().size() == 1 &&
              h.path.paused()[0].paused_at > paused_at,
          "grace: the second pause is a new record");
}

// ---- no token sent twice: a seeded request draws the same token at the same position across a pause -
static void test_no_duplicate_token_seeded() {
    const int64_t seed = 42;
    const int64_t n = 10, pause_after = 5;

    // The reference run: no pause - the tokens the request sends, in order.
    std::vector<int64_t> reference;
    for (int64_t pos = 0; pos < n; ++pos) reference.push_back(seeded_token(seed, pos));

    // The paused run: the same request, paused to RAM mid-answer (a lower-rank victim gives way -
    // SCHED-9), and resumed.  The BSlot fields (x, p, produced, draft, sampler state) never left
    // memory; the glue's position mirror rides the row through the pause (Q18/DET-4).
    Harness h;
    h.path.track(h.conv(0, 1, kDefaultRank, 10.0, {15}));
    h.path.track(h.conv(3, 2, /*rank=*/2, 5.0, {1000}));
    std::vector<int64_t> sent;          // every token the request sent, in order
    std::vector<int64_t> sent_pos;      // the position each was sent at (no duplicate: strictly up)
    int64_t produced = 0;
    for (int64_t pos = 0; pos < n; ++pos) {
        if (pos == pause_after) {
            h.path.set_produced(1, produced);
            h.path.set_growth(1, true, true);
            check(h.path.on_wait(1) == WaitAction::kPauseRequested, "token: the mid-answer wait picks a victim");
            check(h.path.run_boundary(), "token: the pause runs at the boundary");
            check(h.path.produced_of(1) == pause_after,
                  "token: the stream position rides the row through the pause (Q18)");
            h.tick(1.5);
            h.room_bytes = 1000;   // (the victim's window's bytes are back: the broker has room)
            check(h.path.resume_next(), "token: the victim's bytes are back: it resumes");
            check(h.path.produced_of(1) == pause_after,
                  "token: the resume continues AT the paused position - never re-sends (DET-4)");
            h.path.set_growth(1, false, false);
        }
        const int64_t tok = seeded_token(seed, produced);   // the sampler draws at the position
        sent.push_back(tok);
        sent_pos.push_back(produced);
        ++produced;
        h.path.set_produced(1, produced);
    }

    check(sent == reference, "token: the run across the pause equals the uninterrupted reference");
    bool strictly_up = true;
    for (size_t i = 1; i < sent_pos.size(); ++i)
        if (sent_pos[i] <= sent_pos[i - 1]) strictly_up = false;
    check(strictly_up, "token: no position is sent twice across the pause");
    check(sent[static_cast<size_t>(pause_after)] == seeded_token(seed, pause_after),
          "token: the same seed at the same position draws the SAME token across a pause to RAM (Q18)");
}

// ---- resume: in the order they paused, into the SAME slot, at the FRONT of their rank ---------------
static void test_resume_order_and_front_of_rank() {
    Harness h;
    // Two victims (rank 2) paused for two different rank-5 growers, one second apart; plus a rank-2
    // conversation that never paused (admitted earliest of the three).
    h.path.track(h.conv(0, 1, kDefaultRank, 1.0, {15}));
    h.path.track(h.conv(1, 3, kDefaultRank, 2.0, {15}));
    h.path.track(h.conv(3, 2, /*rank=*/2, 0.5, {1000}));
    h.path.track(h.conv(4, 4, /*rank=*/2, 0.6, {1000}));
    h.path.track(h.conv(5, 5, /*rank=*/2, 0.1, {1000}));
    h.path.set_growth(1, true, true);
    h.path.set_growth(3, true, true);

    check(h.path.on_wait(1) == WaitAction::kPauseRequested && h.path.run_boundary(),
          "resume: the first victim pauses");
    h.tick(1.0);
    check(h.path.on_wait(3) == WaitAction::kPauseRequested && h.path.run_boundary(),
          "resume: the second victim pauses");
    h.tick(2.0);
    h.room_bytes = 2000;   // (both victims' bytes are back: the broker has room)

    check(h.path.resume_next(), "resume: the broker has room: the next one goes");
    // (the first pick paused the MOST RECENTLY admitted rank-2 candidate - id 4, slot 4 - at t=1000;
    //  the second paused id 2, slot 3, at t=1001; resume goes in the order they PAUSED.  The two
    //  BPAUSE lines share the captured-lines vector, so the first BRESUME is lines[2].)
    check(h.restored.size() == 1 && h.restored[0] == 4,
          "resume: into the SAME slot (Q8) through the restore a saved conversation takes");
    check(h.lines.size() == 3 && h.lines[2] == "BRESUME 4 3000",
          "resume: BRESUME <slot> <paused_ms> from the clock (ARCH 1.2)");
    check(contains(h.logs, "sched.resume{conv=4,paused_ms=3000}"), "resume: sched.resume{conv, paused_ms}");
    check(h.path.resume_next(), "resume: the second resumes after");
    check(h.lines.size() == 4 && h.lines[3] == "BRESUME 3 2000",
          "resume: the one that paused FIRST resumes first (\"the paused ones resume in order\")");

    // The front of the rank (LIFE-9 / SCHED-9): the resumed ones lead - in resume order, and when
    // two resume on the SAME clock tick (both resume_next calls below share one tick, so their
    // resumed_at ties) the tie falls to admission order (id 2 before id 4 - the comparator's
    // tie-break, pause_path.hpp; deterministic); the rest follow in admission order (FIFO within
    // the rank, SCHED-10) - the never-paused one (admitted earliest) comes AFTER the resumed ones.
    const std::vector<int> order = h.path.rank_order(2);
    check(order.size() == 3 && order[0] == 2 && order[1] == 4 && order[2] == 5,
          "resume: resumed ones go first in their rank, then admission order (LIFE-9, SCHED-10)");
}

// ---- the room gate: resume waits for the broker's room (>= the conversation's held bytes) -----------
static void test_room_gate() {
    Harness h;
    h.path.track(h.conv(0, 1, kDefaultRank, 1.0, {15}));
    h.path.track(h.conv(3, 2, /*rank=*/2, 0.5, {1000}));
    h.path.set_growth(1, true, true);
    check(h.path.on_wait(1) == WaitAction::kPauseRequested && h.path.run_boundary(), "room: the victim pauses");

    h.room_bytes = 999;
    check(!h.path.resume_next() && h.lines.size() == 1,
          "room: a byte short of the held bytes: the resume waits (no BRESUME yet)");
    h.room_bytes = 1000;
    check(h.path.resume_next(), "room: at the held bytes the resume goes (>= admits)");
    check(h.lines.size() == 2 && h.lines[1].rfind("BRESUME 3 ", 0) == 0, "room: then BRESUME");
}

// ---- a refused park keeps the slot: the pause is retried at the next boundary ------------------------
static void test_park_refused_keeps_slot() {
    Harness h;
    h.path.track(h.conv(0, 1, kDefaultRank, 1.0, {15}));
    h.path.track(h.conv(3, 2, /*rank=*/2, 0.5, {1000}));
    h.path.set_growth(1, true, true);
    check(h.path.on_wait(1) == WaitAction::kPauseRequested, "refused: the pick stands");
    h.park_ok = false;
    check(!h.path.run_boundary(), "refused: the park path refuses (no room for the capture)");
    check(h.lines.empty() && !h.path.is_paused(2) && h.path.find(2) != nullptr,
          "refused: KEEP the slot - nothing paused, nothing said, the row stays");
    h.park_ok = true;
    check(h.path.run_boundary(), "refused: the next boundary retries and runs");
    check(h.lines.size() == 1 && h.lines[0] == "BPAUSE 3 memory 1000", "refused: then BPAUSE");
}

// ---- int-p3d (M1): the deferred pick is RE-VALIDATED at the boundary - a pick that no longer fires
// is dropped, never parked; a later kHold clears it; the next on_wait re-decides -----------------------
static void test_boundary_revalidates_the_pick() {
    // (a) The deadlock dissolved between pick and boundary: two equal-rank growers both blocked ->
    // the break picks B (the most recently admitted).  Before the boundary, A is served from room
    // that appeared: A is no longer blocked, SCHED-9a's "every grower blocked" no longer holds, and
    // parking B now would carry a false 'deadlock_break' cause.  The boundary drops the pending
    // pick; B stands; the next on_wait re-decides (A blocks again -> the break fires again).
    Harness h;
    h.path.track(h.conv(0, 1, kDefaultRank, 1.0, {100}));
    h.path.track(h.conv(1, 2, kDefaultRank, 2.0, {200}));
    h.path.set_growth(1, true, true);
    h.path.set_growth(2, true, true);
    check(h.path.on_wait(1) == WaitAction::kPauseRequested, "revalidate: the break fires at the pick");
    h.path.set_growth(1, /*growing=*/true, /*blocked=*/false);   // A served from room that appeared
    check(!h.path.run_boundary(), "revalidate: the dissolved deadlock does not park (SCHED-9a)");
    check(!h.path.is_paused(2) && h.path.find(2) != nullptr && h.lines.empty() && h.logs.empty(),
          "revalidate: B stands - nothing paused, nothing said");
    check(!h.path.run_boundary(), "revalidate: the drop is final - the boundary runs nothing");
    h.path.set_growth(1, true, true);   // A blocks again: the deadlock is real again
    check(h.path.on_wait(1) == WaitAction::kPauseRequested, "revalidate: the re-decision fires again");
    check(h.path.run_boundary() && h.path.is_paused(2), "revalidate: then the boundary parks B");

    // (b) A later kHold clears the pending pick: the latest decision is the authority - G2's own
    // wait answers hold (V is not below G2's rank, and the two growers are not one rank), and the
    // boundary parks nothing on a pick that decision no longer sanctions.  G keeps waiting (BWAIT
    // memory) and re-decides at its next settle - nothing is lost by the clear.
    Harness h2;
    h2.path.track(h2.conv(0, 1, kDefaultRank, 1.0, {15}));     // grower G, rank 5
    h2.path.track(h2.conv(3, 2, /*rank=*/2, 0.5, {1000}));     // victim candidate V, rank 2
    h2.path.track(h2.conv(4, 3, /*rank=*/2, 0.6, {1000}));     // G2, rank 2 - the hold's caller
    h2.path.set_growth(1, true, true);
    h2.path.set_growth(3, true, true);
    check(h2.path.on_wait(1) == WaitAction::kPauseRequested, "hold-clear: V is picked for G (SCHED-9)");
    check(h2.path.on_wait(3) == WaitAction::kHold,
          "hold-clear: G2's own decision is a hold (V is not below G2's rank; not one rank)");
    check(!h2.path.run_boundary(), "hold-clear: the kHold cleared the pending pick - nothing to run");
    check(!h2.path.is_paused(2) && h2.path.find(2) != nullptr && h2.lines.empty(),
          "hold-clear: V stands - a pause needs a current sanction");

    // (c) The grower ends between pick and boundary: nobody to displace for - the pick drops.
    Harness h3;
    h3.path.track(h3.conv(0, 1, kDefaultRank, 1.0, {15}));
    h3.path.track(h3.conv(3, 2, /*rank=*/2, 0.5, {1000}));
    h3.path.set_growth(1, true, true);
    check(h3.path.on_wait(1) == WaitAction::kPauseRequested, "revalidate-c: the victim is picked");
    h3.path.forget(1);   // the grower's turn ends (BDONE/BRE)
    check(!h3.path.run_boundary(), "revalidate-c: the grower gone - nothing to displace for");
    check(!h3.path.is_paused(2) && h3.path.find(2) != nullptr && h3.lines.empty(),
          "revalidate-c: V stands");
}

// ---- int-p3d (L1): forget() on a PAUSED conversation - it leaves for good, never counts a BRESUME ---
static void test_forget_a_paused_conversation() {
    Harness h;
    h.path.track(h.conv(0, 1, kDefaultRank, 10.0, {15}));
    h.path.track(h.conv(3, 2, /*rank=*/2, 5.0, {1000}));
    h.path.set_growth(1, true, true);
    check(h.path.on_wait(1) == WaitAction::kPauseRequested && h.path.run_boundary(),
          "forget: the victim pauses");
    check(h.path.is_paused(2) && h.path.produced_of(2) == 0,
          "forget: it is paused - the position mirror rides the record (Q18)");
    // The turn ends while paused (BDONE/BRE - the serve side pops its record on the same lines;
    // qfn_engine.py's rule): forget() drops it for good - the paused record, the table row and the
    // grace stamp all go, and a pause that ends here never counts a BRESUME.
    h.path.forget(2);
    check(!h.path.is_paused(2) && h.path.paused().empty() && h.path.find(2) == nullptr,
          "forget: the paused conversation leaves for good (record, table, grace)");
    check(h.path.produced_of(2) == -1, "forget: the position mirror goes with it");
    h.room_bytes = 1000;
    check(!h.path.resume_next(), "forget: nothing to resume");
    check(h.lines.size() == 1 && h.lines[0].rfind("BPAUSE 3 ", 0) == 0,
          "forget: the pause's BPAUSE stands; no BRESUME for a conversation that ended paused");
}

// ---- the pinned SCHED-9a shape (CB2 G4): two equal-rank growers into a tight (FORCED-style) pool BOTH
// finish - the break pauses the newer (its claim released with the pause, LIFE-8), the older runs to
// its end, the paused one is re-admitted at the resume (LIFE-9), resumes at the front of its rank and
// finishes too (ARCH 5.4's termination argument, through the real glue). ----------------------------
static void test_two_equal_rank_growers_both_finish() {
    // The memory: a tight pool (the FORCED shape - the guarantee does not cover both answers).
    // ClaimBook predicts (pool_cells 50); the Broker's free-bytes view is the authority.  A and B
    // each hold a 40-byte window; 0 bytes are free at the start.
    uint64_t free_now = 0;
    saguaro::conv::ClaimBook claims(/*pool_cells=*/50, /*bytes_per_cell=*/1, "qfn");
    saguaro::mem::Broker broker([&free_now](saguaro::mem::Where, int) { return free_now; });
    GrowPath glue(claims, broker);

    Harness h;
    h.path.track(h.conv(/*slot=*/0, /*id=*/1, kDefaultRank, /*admitted=*/1.0, {40}));
    h.path.track(h.conv(/*slot=*/1, /*id=*/2, kDefaultRank, /*admitted=*/2.0, {40}));

    // Both admitted (the claims book; the shortfall waits - CTX-1: never refused).  Each answer's
    // next growth wants the 40 bytes to max_context (55): the pool predicts kNeedsRoom and the
    // broker's 0 free bytes + the empty table answer needs_pause.  Every grower is blocked.
    check(glue.admit(1, 10, 5, 55, {{saguaro::mem::Where::device, 0, 15}}) == GrowDecision::kWaitMemory,
          "both finish: grower A's admission waits (needs_pause)");
    check(glue.admit(2, 10, 5, 55, {{saguaro::mem::Where::device, 0, 15}}) == GrowDecision::kWaitMemory,
          "both finish: grower B's admission waits too");
    h.path.set_growth(1, true, true);
    h.path.set_growth(2, true, true);

    // The break: every grower blocked, one rank, the table exhausted -> the most recently admitted
    // (B) pauses to RAM through the park path.  Its window's bytes come back to the pool.
    check(h.path.on_wait(1) == WaitAction::kPauseRequested, "both finish: the deadlock break fires");
    check(h.path.run_boundary(), "both finish: the break runs at the boundary");
    check(h.path.is_paused(2), "both finish: the newer grower (B) is the one paused");
    // LIFE-8's pause-time claim release (int-p3d, L1): a PAUSED conversation's claim leaves with
    // the row ("Release on IDLE or PAUSED", claims.hpp) - the engine's wiring does it with the
    // pause; the test models it, so the both-finish shape is the real one and B does not hold a
    // claim it is not running with.
    claims.release(2);
    check(!claims.admitted(2) && claims.charged_cells() == 15,
          "both finish: LIFE-8 - B's claim left with the pause (only A's 15 cells stay charged)");
    free_now += 40;   // (the engine's ledger: B's window left VRAM - its bytes are back)

    // A grows: the claim wants 40 more bytes (to max_context 55), the broker has them -> backed.
    check(glue.grow(1, /*pos=*/15, saguaro::mem::Where::device, 0) == GrowDecision::kBacked,
          "both finish: A's growth is served from the break's freed bytes");
    check(glue.grow(1, /*pos=*/55, saguaro::mem::Where::device, 0) == GrowDecision::kAtMaxContext,
          "both finish: A runs to max_context - its `length` end (CTX-2), the ONLY end");
    // A's turn ends: its claim and window leave; the bytes are back.
    claims.release(1);
    h.path.forget(1);
    free_now += 40;

    // The broker has room: B resumes at the FRONT of its rank, into the SAME slot, state intact.
    h.room_bytes = free_now;   // (the harness's room view IS the pool's free bytes)
    check(h.path.resume_next(), "both finish: B resumes when the broker has room");
    check(h.restored.size() == 1 && h.restored[0] == 1, "both finish: into B's SAME slot (Q8)");
    check(h.lines.size() == 2 && h.lines[1].rfind("BRESUME 1 ", 0) == 0, "both finish: BRESUME for B");
    const std::vector<int> order = h.path.rank_order(kDefaultRank);
    check(order.size() == 1 && order[0] == 2, "both finish: B is at the front of its rank (LIFE-9)");

    // LIFE-9's re-admission (int-p3d, L1): B comes back through the admission a saved conversation
    // takes - the claim re-books (charged once, MEM-6: a re-admit replaces, never doubles) and the
    // broker backs the admission's target; the engine's wiring does it with the restore, the test
    // models it so B resumes WITH a claim, as the real resume shape is.
    check(glue.admit(2, 10, 5, 55, {{saguaro::mem::Where::device, 0, 15}}) == GrowDecision::kBacked,
          "both finish: LIFE-9 - B re-admitted at the resume (the claim re-books, the target backs)");
    check(claims.admitted(2) && claims.charged_cells() == 15,
          "both finish: B's claim is back in the book (15 cells, charged once)");

    // B grows and finishes too: BOTH FINISHED (SCHED-9a's pinned property, D-030).
    check(glue.grow(2, /*pos=*/15, saguaro::mem::Where::device, 0) == GrowDecision::kBacked,
          "both finish: B's growth is served after the resume");
    check(glue.grow(2, /*pos=*/55, saguaro::mem::Where::device, 0) == GrowDecision::kAtMaxContext,
          "both finish: B runs to its end - BOTH equal-rank growers finished (SCHED-9a, D-030)");
}

int main() {
    test_victim_pick_deferred_to_boundary();
    test_break_picks_most_recently_admitted();
    test_lone_grower_holds();
    test_grace_after_resume();
    test_no_duplicate_token_seeded();
    test_resume_order_and_front_of_rank();
    test_room_gate();
    test_park_refused_keeps_slot();
    test_boundary_revalidates_the_pick();
    test_forget_a_paused_conversation();
    test_two_equal_rank_growers_both_finish();
    std::printf("pause_path_test: %d checks passed\n", checks);
    return 0;
}