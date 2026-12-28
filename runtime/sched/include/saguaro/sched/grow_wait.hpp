// runtime/sched/include/saguaro/sched/grow_wait.hpp - what a chat does while the memory for its next cells is short
// (QFN's engines/qfn/include/saguaro_qfn/program/grow_wait.hpp, D-053 / D-054).  Pure: no clock of its own.
//
// A running answer is never ended while anything could still make room: it HOLDS, retried every kRetryMs, and the
// others go on.  When every running chat holds, the newest one pauses in host RAM (displace.hpp's deadlock_break).
// Only when nothing can give and no answer runs does the StuckClock count; then ONE held answer ends, its
// conversation kept.
#pragma once

#include <cstdint>
#include <vector>

namespace saguaro::sched::grow_wait {

inline constexpr int64_t kRetryMs = 500;
inline constexpr int64_t kSayMs = 30000;                // the "still waits" line
inline constexpr int64_t kStuckMs = 120000;
inline constexpr uint64_t kMovingBytes = 64ull << 20;   // free memory risen by this much: the pressure is moving

/// One chat's hold.  Times are ms of one steady clock.
struct Hold {
    enum class Say { nothing, first, still };
    bool waiting = false, before = false;
    int64_t next = 0, said = 0;

    Say hold(int64_t now, int64_t retry_ms = kRetryMs) {
        next = now + retry_ms;
        if (!waiting) { waiting = true; said = now; return Say::first; }
        if (now - said < kSayMs) return Say::nothing;
        said = now;
        return Say::still;
    }
    bool sits_out(int64_t now) const { return waiting && now < next; }
    void clear() { before = before || waiting, waiting = false; }   // (again before its try has an answer: still the same wait)
    void refused() { waiting = waiting || before; }   // (the try after clear() found no memory either: the same wait goes on)
    void done() { before = false; }                   // (the try went well)
    bool trying() const { return before && !waiting; }   // its try after a wait has no answer yet: it does not count as running
};

/// How long nothing has been able to help the held answers.
struct StuckClock {
    int64_t since = -1;
    uint64_t best = 0;   ///< the most memory seen free since then (a ratchet: a swinging figure cannot reset for ever)

    void reset() { since = -1; }
    bool stuck(bool can_give, bool other_runs, uint64_t available, int64_t now, int64_t stuck_ms = kStuckMs) {
        if (can_give || other_runs) { reset(); return false; }
        if (since < 0 || available >= best + kMovingBytes) { since = now; best = available; return false; }
        return now - since >= stuck_ms;
    }
};

struct Held {
    int row = -1;
    int64_t started = 0;
};
/// The one answer that ends when all are stuck: the most recently admitted (SCHED-9a's rule).  -1: none.
inline int stuck_victim(const std::vector<Held>& held) {
    int row = -1;
    int64_t t = 0;
    for (const Held& h : held)
        if (row < 0 || h.started > t || (h.started == t && h.row > row)) { row = h.row; t = h.started; }
    return row;
}

}  // namespace saguaro::sched::grow_wait
