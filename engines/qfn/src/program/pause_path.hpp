// engines/qfn/src/program/pause_path.hpp - p3-pause-engine (PLAN-migration P3 item 4; wave C):
// the PAUSE / RESUME mechanism at the grow path's tail - what happens when the broker answers
// `needs_pause` (p3-grow-path's BWAIT placeholder), instead of the slot only holding and retrying.
// SPEC LIFE-8, LIFE-9, SCHED-9, SCHED-9a, MEM-7 steps (8)/(9), DRAFT-3; ref/ARCH-saguaro.md 1.2 +
// 5.4; DECISIONS D-001, D-030, D-032.  Header-only and pure like its neighbours (grow_path.hpp,
// displace.hpp): no device, no engine state beyond what the caller hands in, so the CPU test
// (engines/qfn/tests/core/pause_path_test.cpp) drives it with FAKE park/restore hooks.
//
// The decision chain when a grow/admit lands on kWaitMemory (the Broker walked free bytes and the
// table's ranks 1..7 and still came up short - needs_pause):
//   1. sched::pick_victim   (SCHED-9, MEM-7 step (8)): a running conversation of strictly LOWER
//                           base rank pauses.  Inert in P3 - everyone runs at config::kDefaultRank
//                           (5) - but decided and tested here, and live the moment ranks arrive.
//   2. sched::deadlock_break (SCHED-9a, MEM-7 step (9), D-030): every grower blocked, one shared
//                           rank, the table exhausted -> the most recently admitted grower pauses.
//   3. neither: kHold - the wait stands (BWAIT memory, SCHED-11's visible wait), and the slot
//                      retries at the next settle exactly as p3-grow-path step 1 left it.
// The table-first order is the caller's by construction: on_wait is called ONLY on the broker's
// needs_pause, i.e. after free bytes and ranks 1..7 are spent (displace.hpp leaves table_exhausted
// to the caller; this is where it is wired).
//
// The pause itself (LIFE-8): the victim is deferred to the NEXT STEP BOUNDARY - no window of it in
// flight - where its VRAM window + host copy go through the store's park path (generate.cpp's
// park_body, the SAME path idle conversations take) with its drafter state (DRAFT-3), while its
// BSlot fields (x, p, produced, draft, sampler state) stay in engine memory.  One protocol line
// `BPAUSE <slot> <cause> <bytes>` (ARCH 1.2; the serve side keeps the slot record - Q8) and one
// log line `sched.pause{conv, by, bytes, cause}` (+ `sched.deadlock_break{...}` with both
// conversations' sizes for a break, ARCH 5.4).  The cause vocabulary is the serve side's
// (serve/qfn_engine.py _pause_line): "memory" for a displacement, "deadlock_break" for the break.
//
// The resume (LIFE-9, step 2): when the broker has room (the grower finished and its bytes are
// back, or memory returned), the paused conversation restores through the SAME path a saved
// conversation takes, into the SAME slot (Q8), then `BRESUME <slot> <paused_ms>` and
// sched.resume{conv, paused_ms}.  It re-enters at the FRONT of its rank (rank_order), and for
// config::kResumeGraceS (~30 s, D-032/rv-Q3) of decoding it may not be paused again - the grace
// pick_victim reads through resumed_at.  Several paused: they resume in the order they paused
// ("the paused ones resume in order", ARCH 5.4's termination argument).
//
// No token is sent twice across a pause (Q18, DET-4): the conversation's stream position
// (`produced`) rides the row through the paused record and back, unchanged - the BSlot fields
// (x, p, produced, draft, sampler state) never left engine memory, and the park/restore pair
// carries the K/V, recurrent and drafter state (DRAFT-3).  The engine's sampler is a counter RNG
// keyed (seed, request, position) (DET-4), so a seeded request draws the SAME token at the SAME
// position across a pause to RAM: resume continues at `produced`, never re-sends it.  The glue
// keeps the position whole (set_produced / produced_of read it from the live row or, while
// paused, from the record) so the CPU test can pin exactly that.
#pragma once

#include "saguaro/sched/displace.hpp"   // saguaro::sched::pick_victim, deadlock_break, ConvState, DisplaceInput

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::program {

// Why a conversation paused - the BPAUSE cause and the sched.pause cause field.  The two names are
// the serve side's vocabulary (serve/qfn_engine.py _pause_line: memory, game, ..., deadlock_break);
// a displacement pause is a preemption for memory (LIFE-8), the equal-rank break says its own name
// (ARCH 5.4 logs it as sched.deadlock_break).
enum class PauseCause {
    kMemory,         // SCHED-9 / MEM-7 step (8): a lower-base-rank conversation gave way
    kDeadlockBreak,  // SCHED-9a / MEM-7 step (9) / D-030: the equal-rank deadlock break
};

inline const char* pause_cause_name(PauseCause c) {
    return c == PauseCause::kDeadlockBreak ? "deadlock_break" : "memory";
}

// One tracked conversation, as displacement and the pause path see it.  `held` is the conversation's
// bytes per device/host in the caller's fixed order (the displace ConvState's held_bytes; the pause
// event sizes them with held_total).  P3 runs every conversation at config::kDefaultRank (5), so
// pick_victim is inert and only the break is live in production (displace.hpp).
struct PauseConv {
    int slot = -1;                       // the engine's batch slot; it STAYS the conversation's
                                         // across the pause (Q8: BPAUSE does not free the slot)
    int id = -1;
    int base_rank = saguaro::config::kDefaultRank;
    double admitted_at = 0.0;            // seconds; SCHED-9's tie-break reads it
    std::vector<std::uint64_t> held;     // bytes held, per device/host, fixed order
    std::int64_t produced = 0;           // the stream position: tokens produced so far (Q18/DET-4:
                                         // it rides the row through the pause unchanged, so the
                                         // resume continues at it and no token is sent twice)
    bool growing = false;                // wants more memory (ARCH 5.4)
    bool blocked = false;                // its growth is blocked (the broker answered needs_pause)
};

// A conversation that has paused (LIFE-8's PAUSED): no VRAM claim, its state through the park path,
// its slot reserved (Q8), its request still waiting with heartbeats (SCHED-11).  `conv` is the row
// it paused with, kept whole so the resume re-tracks it unchanged (same slot, same held bytes).
struct PausedRecord {
    PauseConv conv;
    double paused_at = 0.0;              // seconds, the caller's clock, when the pause ran
    PauseCause cause = PauseCause::kMemory;
    int by = -1;                         // the conversation it gave way to (the grower)
    std::uint64_t bytes = 0;             // what the park path took (the BPAUSE line's bytes)
};

// What on_wait landed on.
enum class WaitAction {
    kPauseRequested,  // a victim was picked (SCHED-9 or SCHED-9a): the pause is DEFERRED to the
                      // next step boundary - run_boundary() runs it; the grower keeps waiting
                      // (BWAIT memory) until the victim's bytes are freed
    kHold,            // nobody may be displaced (a lone blocked grower, no lower rank, no
                      // deadlock): the wait stands, retried at the next settle (SCHED-11)
};

// The engine's face to the pause mechanism.  park/restore are the store's paths (generate.cpp's
// park_body and the restore a saved conversation takes); emit_line is the protocol writer
// (strata::platform::protocol_printf - the line-protocol report: the pause lines go through it);
// log_line is the stderr house logger; now_s is the caller's clock (the test drives it).
struct PauseHooks {
    // LIFE-8's park: the victim's VRAM window + host copy through the park path, its drafter state
    // with it (DRAFT-3).  The BSlot fields (x, p, produced, draft, sampler state) stay in engine
    // memory - the hook must not touch them.  True = parked; false = refused (KEEP the slot, the
    // pause is retried at the next boundary - the park path's own room rules).
    std::function<bool(int slot)> park;
    // LIFE-9's restore: the paused conversation comes back through the SAME path a saved
    // conversation takes, into the SAME slot (Q8).  True = restored; false = not yet (the resume is
    // retried - the restore path's own waits).
    std::function<bool(int slot)> restore;
    // The bytes free right now for a resume (the Broker's / Ledger's view).  Optional: when set,
    // resume_next waits for room >= the conversation's held bytes ("resume when the broker has
    // room"); when unset the caller decides when there is room and calls resume_next.
    std::function<std::uint64_t()> room;
    // The protocol line (BPAUSE / BRESUME), one complete line without the newline.
    std::function<void(std::string_view)> emit_line;
    // The structured log line (sched.pause / sched.deadlock_break / sched.resume), the house shape.
    std::function<void(std::string_view)> log_line;
    // Seconds, monotonic (the resume grace and paused_ms read it).  Default: steady_clock.
    std::function<double()> now_s;
};

class PausePath {
public:
    PausePath(PauseHooks hooks) : hooks_(std::move(hooks)) {
        if (!hooks_.park || !hooks_.restore || !hooks_.emit_line || !hooks_.log_line)
            throw std::invalid_argument("strata::program::PausePath: park, restore, emit_line and "
                                        "log_line are required (the pause lines go through the "
                                        "protocol writer)");
        if (!hooks_.now_s) {
            hooks_.now_s = [] {
                return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
            };
        }
    }

    // ---- the active table (the engine keeps it beside its slots) -------------------------------------

    // Track a running conversation (admission / resume re-track it).  Keyed by id; re-tracking an
    // id replaces its row.
    void track(const PauseConv& c) {
        for (PauseConv& e : convs_) {
            if (e.id == c.id) { e = c; return; }
        }
        convs_.push_back(c);
    }

    // The growth flags of one conversation (the engine sets them from the slot's BWAIT state:
    // growing = it wants more; blocked = the broker answered needs_pause for it).
    void set_growth(int conv, bool growing, bool blocked) {
        if (PauseConv* e = find_mut(conv)) { e->growing = growing; e->blocked = blocked; }
    }

    // The stream position mirror (Q18/DET-4): the engine updates it as tokens are produced (the
    // BSlot's `produced` is the authority - it never leaves memory across a pause); the glue keeps
    // it whole through the pause so the resume continues at the same position and no token is sent
    // twice.  Unknown conversations are ignored, like set_growth.
    void set_produced(int conv, std::int64_t produced) {
        if (PauseConv* e = find_mut(conv)) e->produced = produced;
    }

    // The position of a running OR paused conversation (the paused record's copy while it is out of
    // the active table); -1 when the path has never seen it.
    std::int64_t produced_of(int conv) const {
        if (const PauseConv* e = find(conv)) return e->produced;
        for (const PausedRecord& p : paused_)
            if (p.conv.id == conv) return p.conv.produced;
        return -1;
    }

    // Drop a conversation for good (its turn ended - BDONE/BRE; a pause that ends here never counts
    // a BRESUME, the serve side pops its record on the same lines).  No lines: the turn is over.
    void forget(int conv) {
        std::erase_if(convs_, [conv](const PauseConv& e) { return e.id == conv; });
        std::erase_if(paused_, [conv](const PausedRecord& p) { return p.conv.id == conv; });
        resumed_at_.erase(conv);
    }

    // ---- step 1: the broker said needs_pause - who gives way (SCHED-9, then SCHED-9a) ---------------

    // Called when the grow/admit glue (GrowPath) lands on kWaitMemory - the Broker walked free
    // bytes and the table's ranks 1..7 and came up short (needs_pause).  The table-first order is
    // this call's contract: DisplaceInput.table_exhausted is TRUE here by construction (displace.hpp
    // leaves the check to the caller; this is where it is wired).  First the victim pick (MEM-7
    // step (8), SCHED-9: strictly lower base rank - inert in P3, everyone is rank 5), then the
    // deadlock break (step (9), SCHED-9a / D-030).  A pick is DEFERRED: run_boundary() runs the
    // park at the next step boundary, where no window of the victim is in flight - and RE-VALIDATES
    // it there (int-p3d, M1: the world may have moved between the pick and the boundary).  Neither
    // fires: kHold - the BWAIT memory wait stands (SCHED-11), retried at the next settle, and any
    // pending pick is cleared: the latest decision is the authority, a pause needs a current
    // sanction (the grower re-decides at its next settle - nothing is lost by the clear).
    WaitAction on_wait(int grower) {
        const double now = hooks_.now_s();
        const std::vector<saguaro::sched::ConvState> view = displace_view();
        saguaro::sched::DisplaceInput in;
        in.convs = view;
        in.grower = grower;
        in.table_exhausted = true;   // the broker's needs_pause IS the table-exhausted fact
        in.now = now;
        if (const auto victim = saguaro::sched::pick_victim(in)) {
            pending_ = Pending{.id = *victim, .cause = PauseCause::kMemory, .by = grower, .grower = grower};
            pending_break_ = saguaro::sched::DeadlockBreakEvent{};   // a new pick clears the other's state
            return WaitAction::kPauseRequested;
        }
        if (const auto ev = saguaro::sched::deadlock_break(in)) {
            pending_ = Pending{.id = ev->paused, .cause = PauseCause::kDeadlockBreak, .by = ev->waiting,
                               .grower = grower};
            pending_break_ = *ev;
            return WaitAction::kPauseRequested;
        }
        pending_.reset();
        pending_break_ = saguaro::sched::DeadlockBreakEvent{};
        return WaitAction::kHold;
    }

    // Run the deferred pause at the next step boundary (the engine calls it from the settle, where
    // no window is in flight - ARCH 2.3's quiet point for the decode set).  No pending pause: false,
    // nothing runs.  The deferred pick is RE-VALIDATED first (int-p3d, M1): the decision is re-run
    // against the CURRENT table (the same table-first order as on_wait), and the pending pick is
    // dropped when it no longer fires - a deadlock dissolved between pick and boundary (a grower
    // served from room that appeared) must NOT park (SCHED-9a's every-grower-blocked would no
    // longer hold and the BPAUSE cause would be false), nor may one whose grower left the table.
    // The dropped pick's grower keeps waiting (BWAIT memory) and the next on_wait re-decides.  The
    // park hook refuses (no room for the capture): false, the pause stays pending and is retried at
    // the next boundary (the slot is KEPT - the park path's own rule).  On success the victim leaves
    // the active table (LIFE-8: a paused conversation is not in it until it resumes), its slot stays
    // reserved (Q8), and the lines go out:
    //   BPAUSE <slot> <cause> <bytes>          (ARCH 1.2, through the protocol writer)
    //   sched.pause{conv, by, bytes, cause}    (ARCH 5.4)
    //   sched.deadlock_break{paused, paused_bytes, waiting, waiting_bytes}   (a break only)
    bool run_boundary() {
        if (!pending_) return false;
        const PauseConv* v = find(pending_->id);
        if (v == nullptr) {   // it ended meanwhile: nothing to pause
            pending_.reset();
            pending_break_ = saguaro::sched::DeadlockBreakEvent{};
            return false;
        }
        if (!revalidate_pending()) {   // M1: the pick no longer fires - drop it, re-decide next wait
            pending_.reset();
            pending_break_ = saguaro::sched::DeadlockBreakEvent{};
            return false;
        }
        const int slot = v->slot;
        if (!hooks_.park(slot)) return false;   // refused: KEEP the slot, retry at the next boundary
        const std::uint64_t bytes = held_sum(*v);
        PausedRecord rec;
        rec.conv = *v;
        rec.paused_at = hooks_.now_s();
        rec.bytes = bytes;
        rec.cause = pending_->cause;
        rec.by = pending_->by;
        paused_.push_back(rec);
        const int victim_id = rec.conv.id;
        std::erase_if(convs_, [victim_id](const PauseConv& e) { return e.id == victim_id; });
        emit_line("BPAUSE " + std::to_string(slot) + " " + pause_cause_name(rec.cause) + " " +
                  std::to_string(bytes));
        log_line("sched.pause{conv=" + std::to_string(victim_id) + ",by=" + std::to_string(rec.by) +
                 ",bytes=" + std::to_string(bytes) + ",cause=" + pause_cause_name(rec.cause) + "}");
        if (rec.cause == PauseCause::kDeadlockBreak) {
            log_line("sched.deadlock_break{paused=" + std::to_string(pending_break_.paused) +
                     ",paused_bytes=" + std::to_string(pending_break_.paused_bytes) +
                     ",waiting=" + std::to_string(pending_break_.waiting) +
                     ",waiting_bytes=" + std::to_string(pending_break_.waiting_bytes) + "}");
        }
        pending_.reset();
        pending_break_ = saguaro::sched::DeadlockBreakEvent{};
        return true;
    }

    // ---- step 2: the resume - when the broker has room, back into the SAME slot (LIFE-9) ------------

    // Resume the next paused conversation: the one that paused FIRST ("the paused ones resume in
    // order", ARCH 5.4's termination argument - the break repeats until one grower fits, and the
    // paused ones resume in order).  The broker-has-room gate: when the `room` hook is set, the
    // resume waits for room >= the conversation's held bytes (the grower that broke the deadlock
    // finished and its bytes are back); when it is unset the caller decides when there is room.
    // The restore hook is the SAME path a saved conversation takes, into the SAME slot (Q8); a
    // false keeps it paused for the next try.  On success:
    //   BRESUME <slot> <paused_ms>           (ARCH 1.2; paused_ms from the caller's clock)
    //   sched.resume{conv, paused_ms}        (ARCH 5.4)
    // and the conversation re-enters the active table at the FRONT of its rank (rank_order), with
    // its resume time stamped for the ~30 s anti-thrash grace (config::kResumeGraceS, D-032):
    // pick_victim skips it inside the grace, so it decodes before it can be paused again.  Its
    // state is intact (LIFE-9): the park/restore pair carried K/V + recurrent state, the drafter
    // state (DRAFT-3) and the sampler's counter; the BSlot fields never left memory.  Returns
    // false when nothing is paused, the room is not there yet, or the restore is not ready.
    bool resume_next() {
        if (paused_.empty()) return false;
        size_t oldest = 0;
        for (size_t i = 1; i < paused_.size(); ++i)
            if (paused_[i].paused_at < paused_[oldest].paused_at) oldest = i;
        const PausedRecord& rec = paused_[oldest];
        if (hooks_.room && hooks_.room() < rec.bytes) return false;   // the broker has no room yet
        if (!hooks_.restore(rec.conv.slot)) return false;             // not ready: retry
        const double now = hooks_.now_s();
        const std::int64_t paused_ms =
            static_cast<std::int64_t>((now - rec.paused_at) * 1000.0 + 0.5);
        emit_line("BRESUME " + std::to_string(rec.conv.slot) + " " + std::to_string(paused_ms));
        log_line("sched.resume{conv=" + std::to_string(rec.conv.id) + ",paused_ms=" +
                 std::to_string(paused_ms) + "}");
        PauseConv c = rec.conv;
        c.growing = false;   // the engine's set_growth drives its flags from here on
        c.blocked = false;
        track(c);
        resumed_at_[c.id] = now;   // LIFE-9's grace: kResumeGraceS of decoding before a pause again
        paused_.erase(paused_.begin() + static_cast<long>(oldest));
        return true;
    }

    // The order a rank's conversations are served in after resumes (LIFE-9: "resumes at the front
    // of its rank"; SCHED-9: "A displaced conversation resumes at the front of its rank").  The
    // resumed ones come first, in the order they resumed; the rest follow in admission order (FIFO
    // within the rank, SCHED-10), id breaking ties.  The engine reads this where it orders a rank's
    // queue (admission after a resume, the displacement's own view); `held`/flags play no part.
    std::vector<int> rank_order(int rank) const {
        std::vector<int> ids;
        for (const PauseConv& e : convs_)
            if (e.base_rank == rank) ids.push_back(e.id);
        std::stable_sort(ids.begin(), ids.end(), [this](int a, int b) {
            const PauseConv& ca = *find(a);
            const PauseConv& cb = *find(b);
            const double ra = resumed_at_of(a), rb = resumed_at_of(b);
            const bool resa = ra >= 0.0, resb = rb >= 0.0;
            if (resa != resb) return resa;                       // resumed ones go first
            if (resa && ra != rb) return ra < rb;                // ...in the order they resumed
            if (ca.admitted_at != cb.admitted_at) return ca.admitted_at < cb.admitted_at;
            return a < b;
        });
        return ids;
    }

    // The last resume's time (negative = never resumed); the grace check reads it.
    double resumed_at(int conv) const { return resumed_at_of(conv); }

    // ---- views (the engine's logs, /metrics and its own ordering read them) --------------------------

    const std::vector<PausedRecord>& paused() const { return paused_; }
    bool is_paused(int conv) const {
        for (const PausedRecord& p : paused_)
            if (p.conv.id == conv) return true;
        return false;
    }
    const PauseConv* find(int conv) const {
        for (const PauseConv& e : convs_)
            if (e.id == conv) return &e;
        return nullptr;
    }
    PauseConv* find_mut(int conv) {
        for (PauseConv& e : convs_)
            if (e.id == conv) return &e;
        return nullptr;
    }
    size_t active_count() const { return convs_.size(); }

private:
    struct Pending {
        int id = -1;
        PauseCause cause = PauseCause::kMemory;
        int by = -1;
        int grower = -1;               // the blocked grower that triggered the pick (int-p3d, M1:
                                       // the boundary re-validates the pick for THIS grower)
    };

    // M1 (int-p3d): re-validate the pending pick against the CURRENT table - the same table-first
    // order as on_wait (SCHED-9's pick, then SCHED-9a's break), for the grower that triggered it,
    // with the same table-exhausted contract.  True when the pick still fires for the pending
    // victim (the park may run); false when the world moved on (a grower served from room that
    // appeared dissolved the deadlock, the grower left the table, the victim's case changed) - the
    // caller drops the pending pick and the next on_wait re-decides.  A re-fired break refreshes
    // pending_break_, so the sched.deadlock_break line carries the current sizes.
    bool revalidate_pending() {
        const double now = hooks_.now_s();
        const std::vector<saguaro::sched::ConvState> view = displace_view();
        saguaro::sched::DisplaceInput in;
        in.convs = view;
        in.grower = pending_->grower;
        in.table_exhausted = true;
        in.now = now;
        if (const auto victim = saguaro::sched::pick_victim(in)) {
            return pending_->cause == PauseCause::kMemory && *victim == pending_->id;
        }
        if (const auto ev = saguaro::sched::deadlock_break(in)) {
            if (pending_->cause == PauseCause::kDeadlockBreak && ev->paused == pending_->id) {
                pending_break_ = *ev;   // the fresh sizes ride the log line
                return true;
            }
        }
        return false;
    }

    static std::uint64_t held_sum(const PauseConv& c) {
        std::uint64_t total = 0;
        for (std::uint64_t b : c.held) total += b;
        return total;
    }

    // The active table as displacement sees it (saguaro::sched::ConvState): every row is running -
    // a paused conversation is not in the table until it resumes (LIFE-8/9).
    std::vector<saguaro::sched::ConvState> displace_view() const {
        std::vector<saguaro::sched::ConvState> view;
        view.reserve(convs_.size());
        for (const PauseConv& e : convs_) {
            saguaro::sched::ConvState c;
            c.id = e.id;
            c.base_rank = e.base_rank;
            c.admitted_at = e.admitted_at;
            c.resumed_at = resumed_at_of(e.id);
            c.growing = e.growing;
            c.blocked = e.blocked;
            c.held_bytes = e.held;
            view.push_back(std::move(c));
        }
        return view;
    }

    // The last resume's time per conversation (LIFE-9's grace reads it through DisplaceInput.now);
    // negative = never resumed.  Step 2's resume fills it; until then every conversation reads
    // "never resumed" (no grace), which is exactly P3's shape today.
    double resumed_at_of(int conv) const {
        auto it = resumed_at_.find(conv);
        return it == resumed_at_.end() ? -1.0 : it->second;
    }

    void emit_line(std::string_view line) const { hooks_.emit_line(line); }
    void log_line(std::string_view line) const { hooks_.log_line(line); }

    PauseHooks hooks_;
    std::vector<PauseConv> convs_;
    std::vector<PausedRecord> paused_;
    std::optional<Pending> pending_;
    saguaro::sched::DeadlockBreakEvent pending_break_;
    std::map<int, double> resumed_at_;
};

}  // namespace strata::program