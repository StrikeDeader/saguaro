// The host-RAM plan (include/saguaro_qfn/core/host_ram_plan.hpp, bl30 - the k5 survey's idea 2): every consumer of
// a QFN load sized from the machine in the fixed priority order - the expert tier first (never reduced below
// what the setup asked unless it cannot fit), then the PLE row cache, the conversation cache, the pinned
// extras - and the cut from the BOTTOM of the order up when the wants' sum is over MemAvailable less the 4 GiB
// the plan keeps.  Pure rule, header-only, no GPU.
#include "saguaro_qfn/core/host_ram_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

using namespace strata::core::hostram;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr uint64_t G = 1ull << 30;
constexpr uint64_t M = 1ull << 20;
bool has(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }
}  // namespace

int main() {
    const uint64_t total = 96 * G;
    {   // a large machine: every want fits, nothing cut, every consumer as asked
        const Wants w{70 * G, 90 * M, 8 * G, 800 * M};
        const Plan p = plan_host_ram(total, 90 * G, w);
        check(p.known && !p.over, "a large machine is not over-committed");
        check(p.room == 90 * G - 4 * G, "the room is the available less the 4 GiB reserve");
        check(p.tier.bytes == 70 * G && !p.tier.cut && p.tier.reason.empty(), "the tier keeps its ask");
        check(p.ple.bytes == 90 * M && !p.ple.cut, "the PLE row cache keeps its ask");
        check(p.conversation.bytes == 8 * G && !p.conversation.cut, "the conversation cache keeps its ask");
        check(p.pinned.bytes == 800 * M && !p.pinned.cut, "the pinned extras keep their ask");
        check(p.cuts.empty(), "nothing cut");
        check(has(p.said, "host RAM plan") && has(p.said, "96.00 GiB total") &&
                  has(p.said, "90.00 GiB available") && has(p.said, "86.00 GiB room") &&
                  has(p.said, "the expert tier 70.00 GiB") && has(p.said, "the PLE row cache 0.09 GiB") &&
                  has(p.said, "the conversation cache 8.00 GiB") && has(p.said, "the pinned extras 0.78 GiB") &&
                  has(p.said, "all as asked"),
              "the start line carries total, available, room and every consumer's budget");
    }
    {   // a small machine: over-committed, the cut comes off the bottom of the order and the tier stands
        // wants 68 + 0.09 + 4 + 0.78 over a 74 GiB host (room 70): cut 2.87 GiB - the pinned extras (0.78)
        // and 2.09 of the conversation cache; the PLE row cache and the tier keep their asks
        const Wants w{68 * G, 90 * M, 4 * G, 800 * M};
        const Plan p = plan_host_ram(total, 74 * G, w);
        check(p.over && p.room == 70 * G, "a 74 GiB available host has a 70 GiB room and is over-committed");
        check(p.pinned.bytes == 0 && p.pinned.cut, "the pinned extras give way first");
        check(p.conversation.bytes == 2 * G - 90 * M && p.conversation.cut, "then the conversation cache gives what is left of the cut");
        check(p.ple.bytes == 90 * M && !p.ple.cut, "the PLE row cache is not reached: the cut is spent");
        check(p.tier.bytes == 68 * G && !p.tier.cut && p.tier.reason.empty(),
              "the expert tier keeps its ask: the order never reaches it while it fits");
        check(p.cuts.size() == 2 && has(p.cuts[0], "the pinned extras: 0.78 -> 0.00 GiB") &&
                  has(p.cuts[1], "the conversation cache: 4.00 -> 1.91 GiB"),
              "the cuts are listed bottom of the order first, with the figures");
        check(p.tier.reason.empty() && p.ple.reason.empty(), "the kept consumers carry no reason");
        check(has(p.said, "the expert tier 68.00 GiB") && has(p.said, "cut 2.87 GiB from the bottom of the order"),
              "the start line says what was cut and why");
    }
    {   // an over-committed machine whose lower consumers are exhausted: the tier is cut too - it cannot fit
        const Wants w{30 * G, 2 * G, 5 * G, 3 * G};
        const Plan p = plan_host_ram(total, 20 * G, w);
        check(p.over && p.room == 16 * G, "a 20 GiB available host has a 16 GiB room");
        check(p.pinned.bytes == 0 && p.conversation.bytes == 0 && p.ple.bytes == 0,
              "the bottom of the order is exhausted down to nothing");
        check(p.tier.bytes == 16 * G && p.tier.cut, "the expert tier gives the rest: it cannot fit below what the order left it");
        check(has(p.tier.reason, "cannot fit"), "the tier's reason says it cannot fit");
        check(p.cuts.size() == 4 && has(p.cuts[0], "the pinned extras") && has(p.cuts[1], "the conversation cache") &&
                  has(p.cuts[2], "the PLE row cache") && has(p.cuts[3], "the expert tier"),
              "the cuts keep the order: pinned, conversation, PLE, tier");
        check(has(p.said, "the expert tier 30.00 -> 16.00 GiB") && has(p.said, "cut 24.00 GiB"),
              "the start line carries the tier's cut and the total");
    }
    {   // a host at or under the reserve: no room at all, every consumer is cut to nothing
        const Wants w{8 * G, 90 * M, 1 * G, 800 * M};
        const Plan p = plan_host_ram(total, 4 * G, w);
        check(p.over && p.room == 0, "a 4 GiB available host leaves no room");
        check(p.tier.bytes == 0 && p.ple.bytes == 0 && p.conversation.bytes == 0 && p.pinned.bytes == 0,
              "every consumer is cut to nothing");
        check(p.tier.cut && p.ple.cut && p.conversation.cut && p.pinned.cut, "and every one of them is marked cut");
    }
    {   // the boundary: the sum exactly at the room fits (the rule is "exceeds", not "meets")
        const Wants w{16 * G, 0, 0, 0};
        const Plan p = plan_host_ram(total, 20 * G, w);
        check(!p.over && p.tier.bytes == 16 * G && !p.tier.cut, "the sum at the room exactly fits, as asked");
    }
    {   // no reading: nothing is cut, every want stands, the line says so
        const Wants w{70 * G, 90 * M, 8 * G, 800 * M};
        const Plan p = plan_host_ram(total, 0, w);
        check(!p.known && !p.over && p.room == 0, "an unknown MemAvailable plans nothing");
        check(p.tier.bytes == 70 * G && p.ple.bytes == 90 * M && p.conversation.bytes == 8 * G &&
                  p.pinned.bytes == 800 * M,
              "every consumer keeps its want");
        check(has(p.said, "MemAvailable unknown"), "the line says the reading is unknown");
    }
    {   // the total unknown (a non-Linux host that reads only the available): the line omits it
        const Plan p = plan_host_ram(0, 90 * G, Wants{70 * G, 0, 0, 0});
        check(!p.over && has(p.said, "90.00 GiB available") && !has(p.said, "total"),
              "the line carries the available without a total");
    }
    {   // a sentinel want (kResidentWhatFits' ~0): the sum saturates, the tier is cut to the room, no crash
        const Plan p = plan_host_ram(total, 90 * G, Wants{std::numeric_limits<uint64_t>::max(), 0, 0, 0});
        check(p.over && p.tier.bytes == p.room && p.tier.cut, "a saturated want is cut to the room");
    }
    std::printf("host_ram_plan_test: %d checks passed\n", checks);
    return 0;
}