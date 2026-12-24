// include/saguaro_qfn/program/grow_wait.hpp - what a decoding slot does while memory for its next window is short
// (generate.cpp's slot_grow_or_end, slot_yarn, hold_slots_vram and the pump).  Pure: no GPU, no clock of its own.
//
// D-053 / D-054: a running answer is never ended while anything could still make room - an idle conversation, a
// cache, another answer that will finish, foreign memory pressure that is moving.  It HOLDS (BWAIT memory), retried
// every kRetryMs.  Only when nothing in the engine can give and no answer runs does the StuckClock count, and after
// kStuckMs ONE held answer ends with the numbers; its conversation is kept, so the next retry can park it and the
// others go on.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program::grow_wait {

inline constexpr int64_t kRetryMs = 500;                  // a held slot's next retry, and the give-way run riding it
inline constexpr int64_t kSayMs = 30000;                  // the "still waits" line
inline constexpr int64_t kStuckMs = 120000;               // nothing can give and nothing runs: this long, then the end
inline constexpr uint64_t kMovingBytes = 64ull << 20;     // free RAM risen by this much: the pressure is moving

/// What the caller (slot_yarn, slot_grow_or_end) tells the pump about a slot.
enum Answer : int {
    kReady = 0,
    kEnded = 1,
    kCardBusy = 2,   ///< a card could give once it is at rest: the slot's group holds back for it
    kHeld = 3,       ///< memory is short: the slot alone sits the window out
};

/// One slot's hold.  Times are ms of one steady clock.
struct Hold {
    enum class Say { Nothing, First, Still };
    bool waiting = false;
    bool ram = false;      ///< host RAM is what it waits for (else VRAM)
    int64_t next = 0, said = 0;

    Say hold(bool for_ram, int64_t now) {
        next = now + kRetryMs;
        ram = for_ram;
        if (!waiting) { waiting = true; said = now; return Say::First; }
        if (now - said < kSayMs) return Say::Nothing;
        said = now;
        return Say::Still;
    }
    bool sits_out(int64_t now) const { return waiting && now < next; }
    void clear() { waiting = false; }
};

/// Whether a hold's retry beats for the watchdog: only when the holds are all the engine has under way.  A window,
/// a draft round or a prompt read in flight beats by itself - one that hangs must still trip the watchdog.
inline bool hold_beats(bool pipe_in_flight, bool reading) { return !pipe_in_flight && !reading; }

/// Whether a group skips its window: nobody can run, or a member waits for a card that comes to rest only when the
/// group holds back.  A member held for memory never stops the others.
inline bool group_skips(int ready, int card_busy, bool can_rest) {
    return ready == 0 || (card_busy > 0 && can_rest);
}

/// How long nothing has been able to help the held answers.
struct StuckClock {
    int64_t since = -1;
    uint64_t best = 0;     ///< the most RAM seen free since then (a ratchet, so a swinging figure cannot reset for ever)

    void reset() { since = -1; }
    /// One retry of a held slot.  `can_give`: something in the engine gave or still may; `other_runs`: another
    /// answer decodes or is read.  True: kStuckMs passed with neither, and with no rise of the free RAM.
    bool stuck(bool can_give, bool other_runs, uint64_t available, int64_t now) {
        if (can_give || other_runs) { reset(); return false; }
        if (since < 0 || available >= best + kMovingBytes) { since = now; best = available; return false; }
        return now - since >= kStuckMs;
    }
};

struct Held {
    int slot = -1;
    int64_t started = 0;   ///< when its answer began
};
/// The one answer that ends when all are stuck: the most recently admitted (SCHED-9a's rule).  -1: none.
inline int stuck_victim(const std::vector<Held>& held) {
    int slot = -1;
    int64_t t = 0;
    for (const Held& h : held)
        if (slot < 0 || h.started > t || (h.started == t && h.slot > slot)) { slot = h.slot; t = h.started; }
    return slot;
}

}  // namespace strata::program::grow_wait
