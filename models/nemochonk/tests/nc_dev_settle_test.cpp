// PLAN-nc-paths-prep-142 step 5: the dev::settle capability gate off card.  Two halves:
//   * the pure table in nc_dev.hpp - speed_path_runnable / measured_cards over the card kinds the
//     inventory (docs/nc-speed-paths-inventory.md) names: CUDA sm_75 and sm_61, with and without
//     the CUDA MMQ library, HIP gfx1201 and HIP unnamed, gpu::fake, CPU;
//   * settle() itself on the CPU build, where card_caps(0) is the empty (CPU) caps: every explicit
//     request is forced off, an empty dev set decides nothing (bind decides later), and the unset
//     default - measured_cards false on CPU - takes every switch to 0 (the child process: the
//     switches() static parses the environment once, so the unset arm runs in its own process).
// No card, no GPU: nc_dev.cpp is compiled in directly, CPU backend.
#include "nemochonk/model/nc_dev.hpp"
#include "nemochonk/moe/moe_pick.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace nemochonk::model::dev;

static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(c)) {                                                   \
            ++g_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                              \
    } while (0)

static CardCaps cuda(int arch, bool lib) {
    CardCaps c;
    c.cuda = true, c.arch = arch, c.moe_read_lib = lib;
    return c;
}
static CardCaps hip(int arch) {
    CardCaps c;
    c.hip = true, c.arch = arch;
    return c;
}

static void test_runnable_table() {
    const CardCaps sm75_lib = cuda(75, true), sm75_nolib = cuda(75, false);
    const CardCaps sm61_lib = cuda(61, true), sm61_nolib = cuda(61, false);
    const CardCaps gfx1201 = hip(1201), hip_unknown = hip(0);
    CardCaps fake;
    fake.fake = true;
    const CardCaps cpu{};
    using P = SpeedPath;
    auto r = [](P p, const CardCaps& c) { return speed_path_runnable(p, c); };

    // CUDA sm_75 with the MMQ library: every path has its code.
    for (P p : {P::kStep, P::kPicks, P::kMoeRead, P::kGdpScan, P::kReadTc, P::kMmvq})
        CHECK(r(p, sm75_lib), "sm_75 + MMQ library runs %d", (int) p);
    CHECK(step_runnable_on_all(1, {sm75_lib}) && step_runnable_on_all(2, {sm75_lib}), "sm_75: eager and recorded steps run");

    // sm_61: the tensor-core paths (STEP, READ_TC) have no sm_61 code; the rest do, with the library.
    CHECK(!r(P::kStep, sm61_lib) && !r(P::kReadTc, sm61_lib), "sm_61: STEP and READ_TC do not run");
    CHECK(r(P::kPicks, sm61_lib) && r(P::kMoeRead, sm61_lib), "sm_61 + MMQ library: PICKS and MOE_READ run");
    CHECK(r(P::kGdpScan, sm61_lib) && r(P::kMmvq, sm61_lib), "sm_61: GDP_SCAN and MMVQ run");
    CHECK(!r(P::kPicks, sm61_nolib) && !r(P::kMoeRead, sm61_nolib), "sm_61 without the MMQ library: PICKS and MOE_READ do not run");

    // sm_75 without the library: only the MMQ-library paths fall out.
    CHECK(r(P::kStep, sm75_nolib) && r(P::kReadTc, sm75_nolib) && r(P::kGdpScan, sm75_nolib) && r(P::kMmvq, sm75_nolib),
          "sm_75 without the library: tensor-core / warp paths still run");
    CHECK(!r(P::kPicks, sm75_nolib) && !r(P::kMoeRead, sm75_nolib), "sm_75 without the library: PICKS and MOE_READ do not run");

    // HIP: GDP_SCAN and MMVQ (multi-column route) run; the CUDA-only paths do not, gfx1201 or not.
    for (const CardCaps& c : {gfx1201, hip_unknown}) {
        CHECK(r(P::kGdpScan, c) && r(P::kMmvq, c), "HIP: GDP_SCAN and MMVQ run (arch %d)", c.arch);
        CHECK(!r(P::kStep, c) && !r(P::kPicks, c) && !r(P::kMoeRead, c) && !r(P::kReadTc, c),
              "HIP: STEP, PICKS, MOE_READ, READ_TC do not run (arch %d)", c.arch);
    }

    // gpu::fake and CPU: no speed path runs.
    for (const CardCaps& c : {fake, cpu})
        for (P p : {P::kStep, P::kPicks, P::kMoeRead, P::kGdpScan, P::kReadTc, P::kMmvq})
            CHECK(!r(p, c), "fake/CPU runs no speed path (%d)", (int) p);

    // On all: one incapable card vetoes the path; no cards named vetoes everything; mode 0 always runs.
    CHECK(!speed_path_runnable_on_all(P::kStep, {sm75_lib, sm61_lib}), "mixed sm_75+sm_61: STEP vetoed");
    CHECK(speed_path_runnable_on_all(P::kMmvq, {sm75_lib, sm61_lib}), "mixed sm_75+sm_61: MMVQ runs on both");
    CHECK(!speed_path_runnable_on_all(P::kMmvq, {}), "no cards: nothing runnable");
    CHECK(step_runnable_on_all(0, {}), "STEP=0 always runnable");
    CHECK(!step_runnable_on_all(1, {sm61_lib}) && !step_runnable_on_all(2, {hip(1201)}),
          "STEP eager and recorded both need CUDA sm_75+");
}

static void test_measured_cards() {
    CHECK(measured_cards({cuda(75, true)}), "one sm_75 card is the measured set");
    CHECK(measured_cards({cuda(75, false), cuda(75, true)}), "two sm_75 cards are the measured set");
    CHECK(!measured_cards({cuda(61, true)}), "sm_61 is not measured");
    CHECK(!measured_cards({cuda(75, true), cuda(61, true)}), "sm_75+sm_61 is not the measured set");
    CHECK(!measured_cards({hip(1201)}), "gfx1201 is not measured");
    CHECK(!measured_cards({}), "no cards is not measured");
}

static void test_settle_clamps_explicit_requests() {
    // The caller set every switch on in the environment before this process read them once.
    const Switches& s = switches();
    CHECK(s.moe_read == 1 && s.gdp_scan == 1 && s.read_tc == 1 && s.picks == 1 && s.mmvq == 1 && s.step == 1,
          "explicit requests parsed as on (STEP=eager -> 1)");
    settle({});   // no card named: decide nothing, bind decides later
    CHECK(s.moe_read == 1 && s.step == 1, "settle({}) leaves the explicit requests alone");
    settle({0});  // CPU build: card_caps(0) is the empty caps, nothing runs
    CHECK(s.moe_read == 0 && s.gdp_scan == 0 && s.read_tc == 0 && s.picks == 0 && s.mmvq == 0 && s.step == 0,
          "on the CPU build every explicit request is forced off");
    CHECK(!nemochonk::moe::pick_wide(), "pick_wide follows the clamped picks");
}

static int run_default_child() {
    // Unset everywhere (the parent cleared the environment): the CPU build is not the measured
    // set, so every switch takes 0 - including step (not 2).
    settle({0});
    const Switches& s = switches();
    CHECK(s.moe_read == 0 && s.gdp_scan == 0 && s.read_tc == 0 && s.picks == 0 && s.mmvq == 0 && s.step == 0,
          "unset on the CPU build: every switch off");
    std::printf("nc_dev_settle[default]: unset defaults off on the CPU build\n");
    return g_fail ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--default-child") == 0) return run_default_child();
    test_runnable_table();
    test_measured_cards();
    // The clamp arm needs the explicit environment before switches() reads it once; the default
    // arm runs in a child with the six variables cleared.
    setenv("NEMOCHONK_MOE_READ", "1", 1);
    setenv("NEMOCHONK_GDP_SCAN", "1", 1);
    setenv("NEMOCHONK_READ_TC", "1", 1);
    setenv("NEMOCHONK_PICKS", "1", 1);
    setenv("NEMOCHONK_MMVQ", "1", 1);
    setenv("NEMOCHONK_STEP", "eager", 1);
    test_settle_clamps_explicit_requests();
    std::string cmd = "env -u NEMOCHONK_MOE_READ -u NEMOCHONK_GDP_SCAN -u NEMOCHONK_READ_TC -u NEMOCHONK_PICKS "
                      "-u NEMOCHONK_MMVQ -u NEMOCHONK_STEP '" + std::string(argv[0]) + "' --default-child";
    const int rc = std::system(cmd.c_str());
    CHECK(rc == 0, "the unset-default child passes (rc %d)", rc);
    if (g_fail) {
        std::fprintf(stderr, "nc_dev_settle: %d of %d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("nc_dev_settle: %d checks pass\n", g_checks);
    return 0;
}
