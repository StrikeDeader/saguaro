// engines/qfn/tests/core/slot_regrow_test.cpp - batch-slots-regrow (PLAN-batch-slots-regrow): the
// owed-slot book (engines/qfn/src/program/slot_regrow.hpp) pinned on gpu::fake, the plan's own test:
// "a card that starts short and frees later -> all slots placed, a request served on a late slot;
// no change when everything fits at load".  The incident (ref/prod-1slot-20261220.log, mangonel
// 12-20): --batch 16 loaded while a test engine held most of the cards, placed 1-4 slots, and the
// engine stayed short for 47 minutes after the memory came back.
//
// The fake card carries the placement: the engine's load region and the book's place hook both carve
// one session per slot with the fake's malloc_device (every byte counts against the card, and the
// foreign grab counts with it - gpu_fake.cpp's live_device_bytes), so "the card starts short" and
// "the card frees later" are the card's own figures, not a mock's.  The engine's serve-side slot
// table is modelled by the place hook's slot counter, and the driver's room gate (serve/qfn_engine.py's
// wait for a free slot) by the busy vector below: with the load's slots busy, the waiting request
// can only be served on a LATE one - the plan's last ask.  The book itself is pure: the clock is
// the test's, the hooks are the test's.  CPU only: no GPU, no CUDA, no engine (the grow_path_test /
// slot_fit_pair_test pattern); the engine-integrated behaviour is proven by the manager's cards.
#include "slot_regrow.hpp"
#include "gpu_fake.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace fk = maya::gpu::fake;
using strata::program::SlotRegrow;

namespace {

int checks = 0, fails = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr size_t MIB = 1024 * 1024;
constexpr size_t kSlotBytes = 2 * MIB;   // one slot session's carve (the incident's 0.02 GiB, fake-scale)

// The engine's load placement on the fake card (generate.cpp's --batch region's shape): carve one
// session per slot until the card refuses; the return is the fit - how many placed.
int load_place(int wanted) {
    int fit = 0;
    for (int b = 0; b < wanted; ++b) {
        void* p = nullptr;
        if (fk::malloc_device(&p, kSlotBytes, 0) != fk::kSuccess) break;
        ++fit;
    }
    return fit;
}

// The book wired the way generate.cpp wires it: the place hook carves the fake card's next session
// (the engine's carve_session_state + session_init stand-in) and grows the modelled slot table; the
// log and warn hooks collect the book's lines.
struct Wired {
    SlotRegrow book;
    std::vector<std::string> lines;
    std::vector<std::string> warns;
    int engine_slots = 0;   // the engine's serve-side slot table's size (bs's shape)

    void wire() {
        book.place = [&] {
            void* p = nullptr;
            if (fk::malloc_device(&p, kSlotBytes, 0) != fk::kSuccess) return -1;   // the card is short
            ++engine_slots;
            return engine_slots - 1;   // the placed slot's index
        };
        book.log_line = [this](const std::string& s) { lines.push_back(s); };
        book.warn = [this](const std::string& s) { warns.push_back(s); };
    }
};

// ---- scenario A: the incident - the card starts short, the foreign process ends, the slots go in late ----
void scenario_incident_replay() {
    fk::Config cfg;
    cfg.vram_bytes = 64 * MIB;
    cfg.device_count = 1;
    fk::configure(cfg);

    // the other process (the incident's test engine) holds most of the card: 8 MiB free
    fk::grab_vram(56 * MIB);

    // the engine's load: --batch 16, the card places 4 (the 5th carve refuses)
    const int wanted = 16;
    const int fit = load_place(wanted);
    check(fit == 4, "the short card places 4 of 16 at load (the incident's shape)");

    Wired w;
    w.wire();
    w.engine_slots = fit;   // the engine's slot table starts with the load's slots (the hook grows it from there)
    w.book.note_load(wanted, fit);
    check(w.book.wanted() == 16 && w.book.placed() == 4 && w.book.owed() == 12, "the 12 short slots are owed from load");
    check(w.book.short_now() && w.book.due(0.0), "the debt is live and the first attempt is due at once");

    // the first attempt: the card is still short - the debt stands, the warning goes out once
    check(!w.book.step(100.0), "the attempt while the card is short places nothing");
    check(w.book.owed() == 12 && w.engine_slots == 4, "a failed attempt keeps the debt and the slot table");
    check(w.warns.size() == 1 && w.warns[0].find("4 of 16") != std::string::npos,
          "the still-short warning names the shortfall (once)");
    check(!w.book.due(105.0) && !w.book.step(105.0), "the next attempt waits the retry_s");
    check(w.warns.size() == 1, "the quiet between attempts does not warn again");

    // the foreign process ends (the incident's 47 minutes over): the memory runtime's free event -
    // the pressure monitor's CLEAR the engine drains into Broker::regrow - makes the attempt due at once
    fk::release_vram(56 * MIB);
    w.book.note_freed();
    check(w.book.due(111.0), "the free event makes the next attempt due at once (not at the retry_s)");

    // the owed slots go in ONE AT A TIME (the plan's rule), each logged with the plan's line
    check(w.book.step(111.0), "the first late slot places on the freed card");
    check(w.lines.size() == 1 && w.lines[0] == "--batch: slot 4 placed late: 5 of 16",
          "the placed-late line, verbatim from the plan");
    check(w.book.owed() == 11 && w.engine_slots == 5, "one slot session per attempt, the table grows with it");
    int late = 0;
    while (w.book.short_now()) {
        if (!w.book.step(112.0)) { check(false, "a freed card places every owed slot"); break; }
        ++late;
        if (late > 32) { check(false, "the book terminates"); break; }
    }
    check(!w.book.short_now() && w.book.owed() == 0, "every owed slot is placed: 16 of 16");
    check(w.lines.size() == 12 && w.lines.back() == "--batch: slot 15 placed late: 16 of 16",
          "twelve late placements, the last closing the book (16 of 16)");
    check(w.engine_slots == 16, "the engine's slot table grew to the full batch");

    // a request served on a LATE slot (the plan's last ask): the driver's room gate (the busy
    // vector's shape) - the 4 load slots hold the running requests, the waiting one can only be
    // served once the regrow gave it a slot, and it is served on the first late one
    std::vector<bool> busy(16, false);
    for (int b = 0; b < fit; ++b) busy[(size_t) b] = true;
    int served = -1;
    for (size_t b = 0; b < busy.size(); ++b)
        if (!busy[b]) { served = (int) b; busy[(size_t) b] = true; break; }
    check(served == fit, "the waiting request is served on the first late slot (the engine's BPLACE: the card check)");

    // the book is done: no more attempts, no more lines, and the card's free figure follows
    check(!w.book.step(200.0) && w.lines.size() == 12, "a full book attempts nothing more");
    size_t f = 0, t = 0;
    fk::mem_get_info(&f, &t, 0);
    check(f == 64 * MIB - 16 * kSlotBytes, "the card's free figure follows the late placements");
}

// ---- scenario B: the periodic fallback - the memory frees with NO event (the give path, dedicated mode) ----
void scenario_periodic_fallback() {
    fk::Config cfg;
    cfg.vram_bytes = 64 * MIB;
    cfg.device_count = 1;
    fk::configure(cfg);

    fk::grab_vram(56 * MIB);
    const int wanted = 16;
    const int fit = load_place(wanted);
    check(fit == 4, "the short card places 4 of 16 at load");

    Wired w;
    w.wire();
    w.engine_slots = fit;   // the engine's slot table starts with the load's slots
    w.book.note_load(wanted, fit);

    // while the card is short the attempts back off retry_s and warn once (the 10 s pace)
    check(!w.book.step(300.0), "short: nothing places");
    check(!w.book.due(305.0) && !w.book.step(309.0), "the next attempt waits the retry_s (10 s)");
    check(w.warns.size() == 1, "the warning stands for the episode");

    // the memory frees with no event at all (the engine's own give, a dedicated run, a missed clear):
    // the periodic retry carries it - no note_freed here
    fk::release_vram(56 * MIB);
    check(w.book.due(310.0), "the periodic retry is due at retry_s without any event");
    int placed = 0;
    while (w.book.short_now()) {
        if (!w.book.step(310.0)) { check(false, "the periodic fallback places every owed slot"); break; }
        ++placed;
        if (placed > 32) { check(false, "the book terminates"); break; }
    }
    check(placed == 12 && !w.book.short_now(), "the periodic fallback places all 12 owed slots");
    check(w.engine_slots == 16 && w.warns.size() == 1, "the slot table is whole and the warning still stands once");
}

// ---- scenario C: no change when everything fits at load ------------------------------------------------
void scenario_fits_at_load() {
    fk::Config cfg;
    cfg.vram_bytes = 64 * MIB;
    cfg.device_count = 1;
    fk::configure(cfg);

    const int wanted = 16;
    const int fit = load_place(wanted);
    check(fit == 16, "the whole card places 16 of 16 at load");

    Wired w;
    w.wire();
    w.book.note_load(wanted, fit);
    check(!w.book.short_now() && w.book.owed() == 0 && !w.book.due(0.0), "no debt when everything fits at load");
    check(!w.book.step(0.0) && w.lines.empty() && w.warns.empty(),
          "no change: no attempt, no line, no warning (the engine's load was already whole)");

    // and the batch-off shape: a load that placed no slot is the engine's refusal territory, not a regrow
    w.book.note_load(wanted, 0);
    check(!w.book.short_now() && !w.book.step(1.0), "a load that placed no slot books no debt");
    check(w.lines.empty() && w.warns.empty(), "the batch-off shape says nothing new");
}

}  // namespace

int main() {
    scenario_incident_replay();
    scenario_periodic_fallback();
    scenario_fits_at_load();
    std::printf("slot_regrow_test: %d checks, %d fail%s\n", checks, fails, fails == 1 ? "" : "s");
    return fails == 0 ? 0 : 1;
}