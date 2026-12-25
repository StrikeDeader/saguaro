// runtime/sched/include/saguaro/sched/displace.hpp - displacement by base rank and the equal-rank
// deadlock break (SPEC SCHED-9, SCHED-9a, SCHED-5 "base rank after admission", LIFE-8/9;
// ARCH 5.4; D-030, D-032).  P3 item 4's policy half: the victim pick and the break, pure functions
// over the caller's conversation table - header-only, CPU-only, no engine, no GPU.
//
// The two decisions the broker makes when the give-way table (MEM-7 (1)-(7)) is exhausted:
//   - pick_victim()     MEM-7 step (8): pause a running conversation of strictly LOWER BASE rank
//                       (SCHED-9; the pause itself is LIFE-8, through the park path);
//   - deadlock_break()  MEM-7 step (9): the equal-rank break (SCHED-9a; D-030).
// P3 runs everything at rank 5 (config::kDefaultRank), so in production the engine sees only the
// break; the rank cases are decided here and tested in runtime/sched/tests/displace_test.cpp.
//
// What is deliberately NOT here:
//   - The effective (aged) rank.  Aging is admission order only (SCHED-5, D-032/rv-Q3): once
//     admitted a request is at its BASE rank for displacement, shares and expert-cache weighting.
//     Displacement compares base ranks, never the aged ones, so no aged rank is an input here.
//   - The give-way table itself (p3-broker-lib): pick_victim/deadlock_break are what the caller
//     consults once the table reports itself exhausted; the caller owns the table and the park.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "saguaro/config/tuning_table_generated.hpp"

namespace saguaro::sched {

// One ACTIVE conversation as displacement sees it (the plan's input list).  A paused or parked
// conversation is not in the caller's table until it resumes (LIFE-8/9), so every row here is
// running: the candidates for MEM-7 step (8) are "running conversations" (SCHED-9).
struct ConvState {
    int id = -1;                            // conversation id
    int base_rank = config::kDefaultRank;   // BASE rank (D-032: displacement compares base ranks;
                                            // the aged rank is admission-only, never an input)
    double admitted_at = 0.0;               // seconds; SCHED-9's tie-break: most recently admitted
    double resumed_at = -1.0;               // seconds of the last resume; negative = never resumed
                                            // (the 30 s grace only follows a resume, LIFE-9)
    bool growing = false;                   // wants more memory (a claim being grown, ARCH 5.4)
    bool blocked = false;                   // its growth is blocked (no free bytes + table empty)
    std::span<const std::uint64_t> held_bytes;  // bytes held, per device/host, in the caller's
                                                // fixed order; the events below sum them (D-030:
                                                // "logged ... with both conversations' sizes")
};

// The bytes a conversation holds, summed over devices and host (the pause event's size field).
inline std::uint64_t held_total(const ConvState& c) {
    std::uint64_t total = 0;
    for (std::uint64_t b : c.held_bytes) total += b;
    return total;
}

// The caller's one question: who may give way to `grower`, and when does the equal-rank break fire.
struct DisplaceInput {
    std::span<const ConvState> convs;   // the active conversations
    int grower = -1;                    // the conversation whose blocked growth is being serviced
    bool table_exhausted = false;       // the whole give-way table (MEM-7 (1)-(7)) is exhausted
    double now = 0.0;                   // seconds; the clock for the resume-grace check (the
                                        // caller's clock, so a CPU test can drive it)
};

inline const ConvState* find_conv(const DisplaceInput& in, int id) {
    for (const ConvState& c : in.convs) {
        if (c.id == id) return &c;
    }
    return nullptr;
}

// SCHED-9: the victim pick.  Returns the victim's conversation id, or nullopt when nobody may be
// displaced for `grower`.  The rules, in order:
//   - the whole give-way table is exhausted (DisplaceInput.table_exhausted): displacement is MEM-7
//     step (8) and steps (1)-(7) always come first - the same guard deadlock_break carries
//     (p3-displace-policy N1);
//   - strictly LOWER base rank only (SCHED-9: "Never an equal or higher base rank"); the grower
//     itself is never a victim;
//   - lowest rank first, then the most recently admitted (SCHED-9's order; the tie-break on equal
//     rank AND equal admitted_at is the higher id, so the pick is deterministic);
//   - a conversation within config::kResumeGraceS of its resume is skipped (the ~30 s anti-thrash
//     decoding grace, D-032/rv-Q3, LIFE-9); a conversation that never resumed has no grace;
//   - the grace check is the only clock use: now - resumed_at < kResumeGraceS skips, >= admits
//     (exactly at the grace the conversation may be displaced again).
// The aged rank plays no part (D-032): a lifted waiter is at its base rank here like any other.
inline std::optional<int> pick_victim(const DisplaceInput& in) {
    if (!in.table_exhausted) return std::nullopt;  // (p3-displace-policy N1: MEM-7 (1)-(7) first, always -
                                                   //  displacement is step (8), as deadlock_break already guards)
    const ConvState* g = find_conv(in, in.grower);
    if (g == nullptr) return std::nullopt;  // no grower in the table: nobody to displace for
    const ConvState* best = nullptr;
    for (const ConvState& c : in.convs) {
        if (c.id == in.grower) continue;
        if (c.base_rank >= g->base_rank) continue;  // strictly LOWER base rank only (SCHED-9)
        if (c.resumed_at >= 0.0 && in.now - c.resumed_at < config::kResumeGraceS) continue;
        if (best == nullptr || c.base_rank < best->base_rank ||
            (c.base_rank == best->base_rank &&
             (c.admitted_at > best->admitted_at ||
              (c.admitted_at == best->admitted_at && c.id > best->id)))) {
            best = &c;
        }
    }
    return best == nullptr ? std::nullopt : std::optional<int>(best->id);
}

// The sched.deadlock_break event's fields (ARCH 5.4): the paused conversation and the one it gives
// way to, each with its held bytes (D-030: "logged as a deadlock break with both conversations'
// sizes").  The caller logs it as one line: sched.deadlock_break{paused, paused_bytes, waiting,
// waiting_bytes}.
struct DeadlockBreakEvent {
    int paused = -1;                 // the conversation that pauses (SCHED-9a)
    std::uint64_t paused_bytes = 0;  // its held bytes, summed over devices/host
    int waiting = -1;                // the grower it gives way to - the one that keeps growing,
                                     // finishes and unblocks the paused one (LIFE-9: the paused one
                                     // resumes at the front of its rank after that)
    std::uint64_t waiting_bytes = 0; // the waiting grower's held bytes
};

// SCHED-9a / D-030: the equal-rank deadlock break.  Returns the event, or nullopt when the break
// must NOT fire.  It fires exactly when:
//   - there is at least one grower (a conversation with `growing` set) and EVERY grower is blocked;
//   - they all share ONE base rank (the equal-rank case; a spread of ranks is SCHED-9's, and a
//     lower-rank grower is never blocked behind an equal-rank one without this break);
//   - the whole give-way table is exhausted (SCHED-9a: "only after the whole give-way table");
//   - there are at least TWO such growers: the break frees one conversation's share FOR another -
//     pausing a lone grower would free nothing for anyone and could not terminate, while ARCH
//     5.4's argument needs a lone conversation left RUNNING ("A lone conversation always fits a
//     valid plan"; "Under FORCED the break repeats until one grower fits, and the paused ones
//     resume in order").  A single blocked grower is the broker's wait path (SCHED-11), not a break.
// When it fires, the MOST RECENTLY admitted grower of that rank pauses (SCHED-9a; ties on
// admitted_at go to the higher id, deterministic); the state and heartbeats are kept by the
// caller's pause path (LIFE-8) and the resume lands at the front of its rank (LIFE-9).
// The event's `waiting` is the grower the caller passed when that grower is not the one paused,
// and otherwise the earliest-admitted grower of the rank besides the paused one - the one that
// runs to completion first and unblocks the paused one.
// The resume grace does not gate the break: SCHED-9a names "the most recently admitted one of that
// rank" with no exception, and the plan's grace rule is written for the victim pick only (a
// just-resumed grower in an equal-rank deadlock is still the most recently admitted one).
inline std::optional<DeadlockBreakEvent> deadlock_break(const DisplaceInput& in) {
    if (!in.table_exhausted) return std::nullopt;  // MEM-7 (1)-(7) first, always (SCHED-9a)
    std::vector<const ConvState*> growers;
    int rank = -1;
    for (const ConvState& c : in.convs) {
        if (!c.growing) continue;
        if (!c.blocked) return std::nullopt;  // every grower blocked, or no deadlock (SCHED-9a)
        if (growers.empty()) {
            rank = c.base_rank;
        } else if (c.base_rank != rank) {
            return std::nullopt;  // they must share ONE rank (the equal-rank case)
        }
        growers.push_back(&c);
    }
    if (growers.size() < 2) return std::nullopt;  // a lone grower: see above (termination, ARCH 5.4)
    const ConvState* paused = growers.front();    // most recently admitted grower of the rank
    const ConvState* earliest = growers.front();  // earliest-admitted grower of the rank
    for (const ConvState* c : growers) {
        if (c->admitted_at > paused->admitted_at ||
            (c->admitted_at == paused->admitted_at && c->id > paused->id)) {
            paused = c;
        }
        if (c->admitted_at < earliest->admitted_at ||
            (c->admitted_at == earliest->admitted_at && c->id < earliest->id)) {
            earliest = c;
        }
    }
    // The grower the caller passed when it is not the one paused; otherwise the earliest-admitted
    // grower besides the paused one - the one that runs to completion first (FIFO within the rank,
    // SCHED-10) and unblocks the paused one.
    const ConvState* waiting = nullptr;
    if (in.grower != paused->id) waiting = find_conv(in, in.grower);
    if (waiting == nullptr || !waiting->growing || waiting->id == paused->id) waiting = earliest;
    if (waiting->id == paused->id) {
        // unreachable while growers.size() >= 2 (earliest != paused then), kept explicit
        waiting = (earliest->id == paused->id) ? growers.back() : earliest;
    }
    DeadlockBreakEvent ev;
    ev.paused = paused->id;
    ev.paused_bytes = held_total(*paused);
    ev.waiting = waiting->id;
    ev.waiting_bytes = held_total(*waiting);
    return ev;
}

}  // namespace saguaro::sched