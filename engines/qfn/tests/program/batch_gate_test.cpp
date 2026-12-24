// Why --batch is off (include/saguaro_qfn/program/batch_gate.hpp): the same gate on every build, and on the Mac build at
// most kMetalMaxSlots slots (its decode window's slots beside the main conversation).  Header-only rule, no GPU.
#include "saguaro_qfn/program/batch_gate.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

using namespace strata::program::batch_gate;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr const char* kMac = "the Mac build runs at most 3 conversations at once";
}  // namespace

int main() {
    // the Mac build: --serve with 2 or 3 slots stays on (its window's slots); 4 or more is refused, and the reasons
    // before it (no --serve, a short --batch) lead as off Metal
    check(off_reason(true, true, 2, false) == nullptr, "Metal: --serve --batch 2 stays on");
    check(off_reason(true, true, 3, false) == nullptr, "Metal: --serve --batch 3 stays on");
    for (const int batch : {4, 8})
        check(off_reason(true, true, batch, false) != nullptr && std::strcmp(off_reason(true, true, batch, false), kMac) == 0,
              "Metal: 4 or more slots refused, said why");
    check(std::strcmp(off_reason(true, false, 2, false), "it needs --serve") == 0, "Metal without --serve: it needs --serve");
    check(off_reason(true, true, 1, false) == nullptr, "Metal --batch 1 stays on (PLAN-solo-loop-removal: one slot is a mode)");

    // no --batch asked: nothing to switch off, nothing to say (on either build)
    check(off_reason(false, false, 0, false) == nullptr, "off Metal without --batch: no reason said");
    check(off_reason(true, false, 0, false) == nullptr, "on Metal without --batch: no reason said");
    check(off_reason(true, true, 0, true) == nullptr, "on Metal, --serve, no --batch: still nothing said");

    // off Metal, the gate's order and words: --serve first, then the slot count, then the split
    check(std::strcmp(off_reason(false, false, 4, false), "it needs --serve") == 0, "no --serve: it needs --serve");
    check(std::strcmp(off_reason(false, false, 1, true), "it needs --serve") == 0,
          "no --serve outranks the split (today's order)");
    check(std::strcmp(off_reason(false, true, -1, false), "it needs 1 or more slots") == 0,
          "a negative --batch says so");
    check(std::strcmp(off_reason(false, true, -2, true), "it needs 1 or more slots") == 0,
          "a negative --batch outranks the split");
    check(std::strcmp(off_reason(false, true, 4, true), "it needs each stage of a layer split on its own GPU") == 0,
          "one GPU carrying several stages: each stage needs its own GPU");

    // and with --serve, real slots and a stage per GPU, --batch stays on off Metal, at any count - one slot included
    // (PLAN-solo-loop-removal step 3: --batch 1 is a mode of its own)
    check(off_reason(false, true, 1, false) == nullptr, "--serve --batch 1 stays on off Metal");
    check(off_reason(false, true, 2, false) == nullptr, "--serve --batch 2 stays on off Metal");
    check(off_reason(false, true, 8, false) == nullptr, "--serve --batch 8 stays on off Metal");

    std::printf("batch_gate_test: %d checks OK\n", checks);
    return 0;
}
