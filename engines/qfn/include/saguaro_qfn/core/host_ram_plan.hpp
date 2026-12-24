// include/saguaro_qfn/core/host_ram_plan.hpp - bl30 (the k5 survey's idea 2, part 1): every host-RAM consumer of a
// QFN load planned from the machine in one fixed priority order.  Pure policy, as resident_policy.hpp and
// park_policy.hpp are: the caller reads the machine (MemTotal, MemAvailable) and the consumers' wants, the
// numbers here decide what each consumer gets and what is cut and why, and the caller prints the plan's one
// start line and carries out the cuts it owns.
//
// THE ORDER (QEngine's host_budget.h:1-30 as the survey quotes it - MIT; nothing of QEngine's is copied, the
// order is re-stated here): the expert RAM tier first, never reduced below what the setup asked unless it
// cannot fit; then the PLE row cache; then the conversation cache; then the pinned extras (the pin reserve and
// the staging / hand-off buffers).  A machine over-committed - the wants' sum over MemAvailable less the 4 GiB
// the plan keeps beside every consumer - is cut from the BOTTOM of the order up: the pinned extras first, then
// the conversation cache, then the PLE row cache, the expert tier last and only when everything below it is
// exhausted and the tier still cannot fit.  When the sum fits, every consumer keeps its want: the plan is then
// identical to the per-consumer sizing each does today.
//
// The setup's estimate carries the same order (tools/qfn_fit.py's host_ram_plan, whose comment names this
// header as the shared rules table), so setup and engine agree on what a load will claim.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace strata::core::hostram {

/// The room the plan keeps beside every consumer: the wants' sum may reach MemAvailable less this, no more -
/// the plan's 4 GiB, the same figure --resident-budget-gib's headroom defaults to (generate.cpp).
inline constexpr uint64_t kReserveBytes = 4ull << 30;

/// What each consumer asks for, in bytes.  0: the consumer asks for nothing here - off, unknown at load, or
/// auto: the conversation cache's auto pool sizes itself from the RAM free at serve start, which is whatever
/// the plan leaves it, so the load-time plan counts it as nothing.
struct Wants {
    uint64_t tier = 0;           ///< the expert RAM tier: --resident-budget-gib, what the setup asked for
    uint64_t ple = 0;            ///< the PLE row cache: --ple-row-cache rows x ROW_BYTES (ple_reader.hpp)
    uint64_t conversation = 0;   ///< the conversation cache: --conversation-cache-mib when it is explicit
    uint64_t pinned = 0;         ///< the pinned extras: the pin reserve (pin_budget.hpp) and the staging buffers
};

/// One consumer's share of the plan.
struct Budget {
    uint64_t bytes = 0;      ///< what the consumer gets
    bool cut = false;        ///< reduced from the want
    std::string reason;      ///< why: empty while the consumer keeps its want
};

/// The whole plan: each consumer's budget, the room it was planned in, the cuts in order, and the one line.
struct Plan {
    Budget tier, ple, conversation, pinned;
    uint64_t total = 0;      ///< the MemTotal the plan was made from (0: unknown)
    uint64_t available = 0;  ///< the MemAvailable it was made from (0: unknown)
    uint64_t wanted = 0;     ///< the sum of the wants (saturating: a sentinel wants, not a crash)
    uint64_t room = 0;       ///< available - kReserveBytes, 0 at or under it
    bool over = false;       ///< wanted > room: the plan cut
    bool known = false;      ///< MemAvailable was read; false: nothing is cut, every want stands
    std::vector<std::string> cuts;   ///< one line per cut consumer, the bottom of the order first
    std::string said;        ///< the one start line: total, available, each consumer's budget, the cuts
};

namespace detail {

/// Bytes as the house says them: "%.2f" GiB.
inline std::string gib(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.2f", (double) bytes / 1073741824.0);
    return buf;
}

inline uint64_t sat_add(uint64_t a, uint64_t b) {
    return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max() : a + b;
}

}  // namespace detail

/// The plan: `mem_total` and `mem_available` as the machine reads them (0: unknown), `wants` as the consumers
/// ask.  Every consumer's budget and reason, the cuts in the order they are cut, and the one start line.
inline Plan plan_host_ram(uint64_t mem_total, uint64_t mem_available, const Wants& wants) {
    Plan p;
    p.total = mem_total;
    p.available = mem_available;
    p.wanted = detail::sat_add(detail::sat_add(detail::sat_add(wants.tier, wants.ple), wants.conversation),
                               wants.pinned);
    p.tier.bytes = wants.tier;
    p.ple.bytes = wants.ple;
    p.conversation.bytes = wants.conversation;
    p.pinned.bytes = wants.pinned;
    if (mem_available == 0) {   // no reading: nothing is cut, every want stands (the caller's own fallbacks do the rest)
        p.said = "host RAM plan: MemAvailable unknown - every consumer keeps its want";
        return p;
    }
    p.known = true;
    p.room = mem_available > kReserveBytes ? mem_available - kReserveBytes : 0;
    const std::string total_said = mem_total > 0 ? detail::gib(mem_total) + " GiB total, " : "";
    if (p.wanted <= p.room) {   // it fits: identical to the per-consumer sizing each does today
        p.said = "host RAM plan: " + total_said + detail::gib(mem_available) + " GiB available, " +
                 detail::gib(p.room) + " GiB room (the " + detail::gib(kReserveBytes) +
                 " GiB kept beside every consumer): the expert tier " + detail::gib(wants.tier) +
                 " GiB, the PLE row cache " + detail::gib(wants.ple) + " GiB, the conversation cache " +
                 detail::gib(wants.conversation) + " GiB, the pinned extras " + detail::gib(wants.pinned) +
                 " GiB - all as asked, the sum " + detail::gib(p.wanted) + " GiB fits the room";
        return p;
    }
    // Over-committed: cut from the bottom of the order up - the pinned extras first, then the conversation
    // cache, then the PLE row cache, the expert tier last (it cannot fit below what the order leaves it).
    p.over = true;
    uint64_t need = p.wanted - p.room;
    const std::string why = "over-committed: the wants' sum " + detail::gib(p.wanted) + " GiB is over the " +
                            detail::gib(p.room) + " GiB room (MemAvailable less the " +
                            detail::gib(kReserveBytes) + " GiB kept); cut from the bottom of the order";
    auto cut = [&](Budget& b, uint64_t want, const char* name) {
        if (need == 0 || want == 0) return;
        const uint64_t take = std::min(want, need);
        b.bytes = want - take;
        need -= take;
        b.cut = true;
        b.reason = why + " (" + detail::gib(take) + " GiB of " + name + ")";
        p.cuts.push_back(std::string(name) + ": " + detail::gib(want) + " -> " + detail::gib(b.bytes) +
                         " GiB (" + b.reason + ")");
    };
    cut(p.pinned, wants.pinned, "the pinned extras");
    cut(p.conversation, wants.conversation, "the conversation cache");
    cut(p.ple, wants.ple, "the PLE row cache");
    cut(p.tier, wants.tier, "the expert tier");
    if (p.tier.cut)
        p.tier.reason += "; the expert tier cannot fit below what the order left it";
    auto shown = [](const Budget& b, uint64_t want) {
        return b.cut ? detail::gib(want) + " -> " + detail::gib(b.bytes) + " GiB"
                     : detail::gib(b.bytes) + " GiB";
    };
    p.said = "host RAM plan: " + total_said + detail::gib(mem_available) + " GiB available, " +
             detail::gib(p.room) + " GiB room (the " + detail::gib(kReserveBytes) +
             " GiB kept beside every consumer): the expert tier " + shown(p.tier, wants.tier) +
             ", the PLE row cache " + shown(p.ple, wants.ple) + ", the conversation cache " +
             shown(p.conversation, wants.conversation) + ", the pinned extras " + shown(p.pinned, wants.pinned) +
             " - the sum " + detail::gib(p.wanted) + " GiB is over the room: cut " +
             detail::gib(p.wanted - p.room) + " GiB from the bottom of the order (the pinned extras first, then "
             "the conversation cache, then the PLE row cache, the expert tier last)";
    return p;
}

}  // namespace strata::core::hostram