// engines/qfn/src/program/slot_regrow.hpp - batch-slots-regrow (PLAN-batch-slots-regrow):
// the OWED-SLOT book - a --batch that placed fewer slots at load than it asked for owes the rest,
// and the owed slots are placed late, as the memory frees, instead of being dropped for the run's
// life.  The incident (ref/prod-1slot-20261220.log, mangonel 12-20, v1.3.13): the engine loaded
// while a test engine held most of CUDA0..CUDA3, --batch 16 placed 1 slot ("slot 10's session does
// not fit on CUDA0 (0.02 GiB each, 0.02 GiB free); 10 slots", then "elastic slot 1 has no budget
// left on CUDA0; 1 slot"), the other process ended 47 minutes later - and the engine stayed at 1
// slot: 8 agents queued behind one answer.  D-041/D-044: warn and go on - the shortfall is said at
// load (the engine's WARNING lines are), the requests are never refused for it, and the engine never
// stops over it; what was missing is the retry.
//
// WHY A LIBRARY, NOT MORE LAMBDAS IN main() (the grow_path.hpp / pause_path.hpp rule): the decision
// this book carries - what is owed, when the next attempt is due, when to say so - must be right,
// and it is the part a CPU test can drive whole.  The placement itself is the engine's (the slot's
// sessions carve on every stage, the MTP drafter loads, the serve-side slot tables grow); the book
// never touches a device: it counts, it paces, it logs.  generate.cpp's load region records the
// debt (note_load), the pressure clear records the free event (note_freed), the serve loop's ~1 Hz
// park tick drives it (step).
//
// WHERE 1.4'S FREE/GIVE-BACK EVENTS ARE, AND WHERE THEY ARE NOT (the plan's first ask):
//   - the memory runtime HAS free events: a foreign process leaving posts a CLEAR PressureRequest
//     (want == 0) through the PressureMonitor, and the engine's foreign_pressure_step drains it into
//     Broker::regrow() (runtime/mem pressure.hpp/broker.hpp; the engine's fp_q).  That clear is the
//     event this book listens to: note_freed() makes the next attempt due at once.
//   - the engine's OWN give paths (SAGUARO_ELASTIC_SLOTS_GIVE filling the slot budget back, the
//     elastic-idle cache handing chunks back, a dedicated-mode run with no pressure monitor at all,
//     a clear the drain missed) post no event.  Those are covered by the periodic fallback: while
//     short, an attempt is due every retry_s (10 s by default - the plan's "every 10 s while
//     short"), and step() is called from the serve loop's ~1 Hz pace, so the attempt rides the
//     loop's own quiet point.
//
// ONE SLOT SESSION PER CARD AT A TIME (the plan's rule): step() places AT MOST one slot per call -
// the next owed one - and the engine's place hook carves that one slot's sessions (one per stage)
// and grows the serve-side tables for it.  A failure keeps the debt, backs off retry_s and warns
// once per episode; success logs the plan's line ("--batch: slot N placed late: M of W") and the
// next owed slot is due at the next step, so a card that freed in bulk fills slot by slot without
// ever taking more than one session at a time.
//
// WHERE QFN HAS NO DESIGN (the plan's last ask, said plainly): QFN's slot-session code places once,
// at load (generate.cpp's --batch region), and has NEVER retried - there is no late-placement
// design in engines/qfn to port, and this book is the first.  What it reuses is the memory runtime's
// event face (the CLEAR above) and the engine's existing serve-loop pace (park tick), nothing else.
// A debt is only booked when the batch is ON at load (at least one slot placed): a load that placed
// none (--batch off, or not one session fits) is the engine's refusal/warning territory, not a regrow.
#pragma once

#include <cstdio>
#include <functional>
#include <string>

namespace strata::program {

class SlotRegrow {
public:
    // ---- the engine's hooks (set once, before the first note_load/step) --------------------------------
    // Place the next owed slot: carve its sessions on every stage, load its drafter, grow the
    // serve-side slot tables, and return the slot's index.  -1: the memory is not there (or the
    // placement failed) - the debt stands and the next attempt is retry_s away.  The hook owns ALL
    // of the placement; a false return must leave the engine exactly as it was (the partial carves
    // the hook made are the hook's to free).
    std::function<int()> place;
    // The placed-late line, verbatim from the plan: "--batch: slot N placed late: M of W".  The
    // engine's hook prefixes it ("saguaro serve: ...") and writes it where the load's lines go.
    std::function<void(const std::string&)> log_line;
    // The once-per-episode still-short warning (optional; the engine's hook prefixes WARNING).  The
    // book warns at the first failed attempt and stays quiet until a slot is placed again - the
    // load's WARNING lines already said the shortfall, this says the retry is running (the 47
    // minutes of silence are the incident, not the fix).  The text names no cause on purpose: a
    // failed attempt is either the memory not being there or the gate saying a read is beside the
    // slots (generate.cpp's regrow_ok), and the book cannot tell them apart from the hook's -1 -
    // the re-review's nit: "while the memory is held" misnamed the gate-blocked case.
    std::function<void(const std::string&)> warn;

    // The periodic fallback's pace while short (the plan: "every 10 s while short").
    double retry_s = 10.0;

    // ---- the load's answer (generate.cpp's --batch region, once, before the serve loop) ----------------
    // `wanted`: what --batch asked for.  `placed`: how many slots the load placed (the memory's
    // answer - the fit after the stages' carves, before any window clamp; the clamped slots are the
    // window's limit, not the memory's, and are NOT owed).  A debt is booked only when the batch is
    // on (placed >= 1) and the memory left slots owed (wanted > placed); otherwise the book is
    // empty and every step is a no-op.  The first attempt is due at once (a card that already freed
    // places before the first request).
    void note_load(int wanted, int placed) {
        wanted_ = 0;
        placed_ = 0;
        warned_ = false;
        next_try_ = 0.0;
        if (placed >= 1 && wanted > placed) {
            wanted_ = wanted;
            placed_ = placed;
        }
    }

    // ---- the memory runtime's free event (the pressure clear) -------------------------------------------
    // A foreign process left and the card's memory is the engine's again (the CLEAR the engine's
    // foreign_pressure_step drains into Broker::regrow).  The next attempt is due at once; the
    // periodic fallback stands behind it for the gives that post no event.
    void note_freed() { next_try_ = 0.0; }

    // ---- the serve loop's ~1 Hz drive (park tick) ---------------------------------------------------------
    // One attempt when due, at most one slot session per call (the plan's one-at-a-time rule).
    // True: a slot was placed (the log_line hook ran).  False: nothing due, nothing placed, or the
    // placement failed (the debt stands, the next attempt is retry_s away, the warn hook ran once).
    bool step(double now_s) {
        if (owed() <= 0) return false;
        if (now_s < next_try_) return false;
        if (!place) return false;
        const int slot = place();
        if (slot < 0) {
            next_try_ = now_s + retry_s;
            if (!warned_) {
                warned_ = true;
                if (warn) {
                    char buf[192];
                    std::snprintf(buf, sizeof buf,
                                  "--batch: still short: %d of %d slot%s placed; retrying every %.0f s "
                                  "until it fits (warn and go on: D-041)",
                                  placed_, wanted_, placed_ == 1 ? "" : "s", retry_s);
                    warn(buf);
                }
            }
            return false;
        }
        ++placed_;
        if (log_line) {
            char buf[128];
            std::snprintf(buf, sizeof buf, "--batch: slot %d placed late: %d of %d", slot, placed_, wanted_);
            log_line(buf);
        }
        warned_ = false;
        next_try_ = now_s;   // the next owed slot is due at the next step (one session per attempt)
        return true;
    }

    // ---- the views (the engine's logging and the test's checks) ------------------------------------------
    int wanted() const { return wanted_; }
    int placed() const { return placed_; }
    int owed() const { return wanted_ - placed_; }
    bool short_now() const { return owed() > 0; }
    bool due(double now_s) const { return owed() > 0 && now_s >= next_try_; }

private:
    int wanted_ = 0;       // what --batch asked for (0: no debt booked)
    int placed_ = 0;       // how many are placed: the load's plus the late ones
    double next_try_ = 0.0;   // the next attempt is due at this clock reading (seconds)
    bool warned_ = false;  // the still-short warning stood for this episode
};

}  // namespace strata::program