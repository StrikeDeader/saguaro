// src/core/arch_defaults_test.cpp - the per-architecture default table (no GPU needed).
#include "saguaro_qfn/core/arch_defaults.hpp"
#include "saguaro_qfn/core/gfx12_platform_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

static void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

int main() {
    using namespace strata::core;
    unset("SAGUARO_GFX1151_DEFAULTS");
    // other architectures (and CUDA, which passes an empty name): nothing
    CHECK(arch_default_env("gfx1100").empty());
    CHECK(arch_default_env("gfx1150").empty());
    CHECK(arch_default_env("gfx1152").empty());
    CHECK(arch_default_env("gfx11510").empty());   // not a prefix match
    CHECK(arch_default_env("").empty());
    CHECK(arch_default_env(nullptr).empty());
    // gfx1151, plain and with its feature suffix: the table, and no bit-changing switch in it
    for (const char* a : {"gfx1151", "gfx1151:sramecc-:xnack-"}) {
        const auto t = arch_default_env(a);
        CHECK(t.size() >= 10);
        for (const auto& kv : t) {
            CHECK(kv.first.rfind("SAGUARO_", 0) == 0);
            for (const char* bits : {"SAGUARO_PF_GEMM", "SAGUARO_PF_FUSED", "SAGUARO_HC_UPMIX", "SAGUARO_PA_FAST", "SAGUARO_HIP_WMMA",
                                     "SAGUARO_SELECT_WMMA", "SAGUARO_HC_Q8", "SAGUARO_PF_HCDOWN", "SAGUARO_WMMA_GEMM"})
                CHECK(kv.first != bits);
        }
    }
    // gfx12: the five prompt switches plus 9165's packed Q8_0 decode layout; no bit-changing one.  9165's four
    // batch-stack rows are out since the 12-13 mortar crash (PLAN-gfx12-ckpt-capture): as gfx12 defaults they put an
    // admission's checkpoint restore's commit-event wait (generate.cpp:2497) next to the serve thread's window
    // captures on the verifier's stream, which HIP forbids and which ended the engine - opt-in only now.
    unset("SAGUARO_GFX12_DEFAULTS");
    for (const char* a : {"gfx1200", "gfx1201", "gfx1201:sramecc-:xnack-"}) {
        const auto t = arch_default_env(a);
        CHECK(t.size() == 6);
        for (const auto& kv : t) CHECK(kv.first != "SAGUARO_HCD_EXACT");
        for (const auto& kv : t) {
            CHECK(kv.first != "SAGUARO_SH_STREAM" && kv.first != "SAGUARO_PF_GEMM" &&
                  kv.first != "SAGUARO_PF_FUSED");
        }
        // The pending and opt-in items stay out of the table until their own card tests clear them (the house rule,
        // grid_pad.hpp:14): SAGUARO_GRID_PAD (port-grid-pad; REPORT-port-grid-pad.md's A/B on our stack is the gate),
        // SAGUARO_Q8_ONE_COPY (gfx12-q8-onecopy: opt-in on HIP by design, SETTINGS.md's row), and the two RDNA kernel
        // switches PLAN-arch-rdna-kernels ships opt-in until the combined mortar card load prices them
        // (SAGUARO_KQL, SAGUARO_WMMA_GEMM).
        for (const auto& kv : t) {
            CHECK(kv.first != "SAGUARO_GRID_PAD" && kv.first != "SAGUARO_Q8_ONE_COPY" &&
                  kv.first != "SAGUARO_KQL" && kv.first != "SAGUARO_WMMA_GEMM");
        }
        for (const char* w : {"SAGUARO_Q8_PACKED"}) {
            bool found = false;
            for (const auto& kv : t) found = found || (kv.first == w && kv.second == "1");
            CHECK(found);
        }
        for (const char* w : {"SAGUARO_CKPT_POOL", "SAGUARO_SLOT_CKPT_MOVE",
                              "SAGUARO_SLOT_COPY_DIRECT", "SAGUARO_SLOT_COPY_BATCHSYNC"}) {
            bool found = false;
            for (const auto& kv : t) found = found || (kv.first == w);
            CHECK(!found);
        }
    }
    CHECK(arch_default_env("gfx12010").empty());
    put("SAGUARO_GFX12_DEFAULTS", "0");
    CHECK(arch_default_env("gfx1201").empty());
    unset("SAGUARO_GFX12_DEFAULTS");
    // a user's setting wins, whatever it is; the rest are set
    put("SAGUARO_TSUM", "0");
    unset("SAGUARO_QFUSE");
    const auto set = apply_arch_defaults("gfx1151");
    CHECK(std::getenv("SAGUARO_TSUM") != nullptr && std::string(std::getenv("SAGUARO_TSUM")) == "0");
    CHECK(std::getenv("SAGUARO_QFUSE") != nullptr && std::string(std::getenv("SAGUARO_QFUSE")) == "1");
    for (const auto& n : set) CHECK(n != "SAGUARO_TSUM");
    // the opt-out
    put("SAGUARO_GFX1151_DEFAULTS", "0");
    CHECK(arch_default_env("gfx1151").empty());
    CHECK(apply_arch_defaults("gfx1151").empty());
    // the two approved gfx12 prompt defaults (WMMA attention, Q2_0 fused experts): on for Linux, off for Windows
    CHECK(gfx12_prompt_defaults_on(false));
    CHECK(!gfx12_prompt_defaults_on(true));
#if defined(_WIN32)
    CHECK(!kGfx12PromptDefaultsOn);
#else
    CHECK(kGfx12PromptDefaultsOn);
#endif
    // 153-igpu: the matrix-core prompt set of the integrated Radeons, chosen by the UMA flag AND the architecture.
    // Mock device properties: {gcnArchName, integrated}.
    struct Mock { const char* name; const char* gcn; bool integrated; bool expect_on; };
    const Mock mocks[] = {
        {"Radeon 780M (Phoenix, UMA)",          "gfx1103",                 true,  true},
        {"Radeon 780M with feature suffix",     "gfx1103:sramecc-:xnack-", true,  true},
        {"Radeon 890M (Strix Point, UMA)",      "gfx1150",                 true,  true},
        {"Radeon 8060S (Strix Halo, UMA)",      "gfx1151",                 true,  true},
        {"RX 7900 XTX (dGPU)",                  "gfx1100",                 false, false},
        {"RX 7800 XT (dGPU)",                   "gfx1101",                 false, false},
        {"R9700 (dGPU)",                        "gfx1201",                 false, false},
        {"RX 9060 (dGPU)",                      "gfx1200",                 false, false},
        {"RX 6800 (dGPU)",                      "gfx1030",                 false, false},
        {"a gfx1103 reported as a discrete card", "gfx1103",               false, false},
        {"a gfx1151 reported as a discrete card", "gfx1151",               false, false},
        {"Radeon 860M (Krackan, no kernels)",   "gfx1152",                 true,  false},
        {"older iGPU (gfx1036, no kernels)",    "gfx1036",                 true,  false},
        {"an integrated gfx1201 would not get it", "gfx1201",              true,  false},
        {"CUDA (no gcn name)",                  "",                        true,  false},
    };
    unset("SAGUARO_IGPU_DEFAULTS");
    unset("SAGUARO_IGPU_PROMPT_SET");
    // 021-minipc: with nothing set the prompt set is the default of the Radeon 780M only (gfx1103, integrated, not Windows)
    CHECK(kIgpuPromptSetDefaultOn);
    CHECK(igpu_prompt_set_enabled("gfx1103", false));
    CHECK(igpu_prompt_set_enabled("gfx1103:sramecc-:xnack-", false));
    CHECK(!igpu_prompt_set_enabled("gfx1103", true));        // Windows: not tested
    for (const char* g : {"gfx1150", "gfx1151", "gfx1100", "gfx1201", "gfx1152", "", "gfx11030"}) CHECK(!igpu_prompt_set_enabled(g, false));
    CHECK(!igpu_prompt_set_enabled(nullptr, false));
    for (const Mock& m : mocks) {
        const bool want = m.expect_on && std::string(m.gcn).rfind("gfx1103", 0) == 0;
#if defined(_WIN32)
        CHECK(igpu_default_env(m.gcn, m.integrated).empty());
#else
        CHECK(igpu_default_env(m.gcn, m.integrated).size() == (want ? 5u : 0u));
#endif
    }
#if !defined(_WIN32)
    for (const char* k : {"SAGUARO_HIP_WMMA", "SAGUARO_PF_GEMM", "SAGUARO_PA_FAST", "SAGUARO_SELECT_WMMA", "SAGUARO_HC_UPMIX"}) unset(k);
    CHECK(apply_arch_defaults("gfx1103", true).size() == 5);       // a 780M gets the set with nothing set
    for (const char* k : {"SAGUARO_HIP_WMMA", "SAGUARO_PF_GEMM", "SAGUARO_PA_FAST", "SAGUARO_SELECT_WMMA", "SAGUARO_HC_UPMIX"}) unset(k);
    CHECK(apply_arch_defaults("gfx1150", true).empty());           // 880M / 890M: no hardware, stays as it was
    for (const char* k : {"SAGUARO_HIP_WMMA", "SAGUARO_PF_GEMM", "SAGUARO_PA_FAST", "SAGUARO_SELECT_WMMA", "SAGUARO_HC_UPMIX"}) unset(k);
#endif
    // the off switches
    put("SAGUARO_IGPU_PROMPT_SET", "0");
    CHECK(!igpu_prompt_set_enabled("gfx1103", false));
    CHECK(igpu_default_env("gfx1103", true).empty());
    unset("SAGUARO_IGPU_PROMPT_SET");
    put("SAGUARO_IGPU_DEFAULTS", "0");
    CHECK(!igpu_prompt_set_enabled("gfx1103", false));
    unset("SAGUARO_IGPU_DEFAULTS");
    // opt-in per run for the other arches: SAGUARO_IGPU_PROMPT_SET=1; the checks below run with it on (every mock arch of the list)
    put("SAGUARO_IGPU_PROMPT_SET", "1");
    CHECK(igpu_prompt_set_enabled("gfx1150", false));
    put("SAGUARO_IGPU_DEFAULTS", "0");
    CHECK(!igpu_prompt_set_enabled("gfx1150", false));   // the whole-set off switch wins
    unset("SAGUARO_IGPU_DEFAULTS");
    for (const Mock& m : mocks) {
        const auto t = igpu_default_env(m.gcn, m.integrated);
        CHECK(t.empty() == !m.expect_on);
        if (m.expect_on) {
            CHECK(t.size() == 5);
            const char* want[] = {"SAGUARO_HIP_WMMA", "SAGUARO_PF_GEMM", "SAGUARO_PA_FAST", "SAGUARO_SELECT_WMMA", "SAGUARO_HC_UPMIX"};
            for (const char* w : want) {
                bool found = false;
                for (const auto& kv : t) found = found || (kv.first == w && kv.second == "1");
                CHECK(found);
            }
            for (const auto& kv : t) CHECK(kv.first != "SAGUARO_PF_FUSED" && kv.first != "SAGUARO_HC_Q8" && kv.first != "SAGUARO_PF_HCDOWN");
        }
        if (!m.expect_on) std::printf("  (not on) %s\n", m.name);
    }
    CHECK(igpu_default_env(nullptr, true).empty());
    CHECK(igpu_prompt_defaults_arch("gfx1103") && igpu_prompt_defaults_arch("gfx1150") && igpu_prompt_defaults_arch("gfx1151"));
    CHECK(!igpu_prompt_defaults_arch("gfx11030") && !igpu_prompt_defaults_arch("gfx1100") && !igpu_prompt_defaults_arch("gfx1201"));
    // the exact tables are untouched: gfx1103 / gfx1150 stay out of arch_default_env, gfx1151 keeps no bit-changing switch
    CHECK(arch_default_env("gfx1103").empty());
    // the opt-out of the whole set
    put("SAGUARO_IGPU_DEFAULTS", "0");
    CHECK(igpu_default_env("gfx1103", true).empty());
    unset("SAGUARO_IGPU_DEFAULTS");
    put("SAGUARO_IGPU_PROMPT_SET", "0");
    CHECK(igpu_default_env("gfx1103", true).empty());
    put("SAGUARO_IGPU_PROMPT_SET", "1");
    // apply: a discrete card sets nothing, an iGPU sets the five, a switch the user set (even to 0) is kept
    const char* five[] = {"SAGUARO_HIP_WMMA", "SAGUARO_PF_GEMM", "SAGUARO_PA_FAST", "SAGUARO_SELECT_WMMA", "SAGUARO_HC_UPMIX"};
    for (const char* k : five) unset(k);
    CHECK(apply_arch_defaults("gfx1100", false).empty());
    // a discrete gfx1201 card takes the gfx12 table (its own defaults, 9165's repack included), never the iGPU set.  The
    // table's six switches are unset first so the check does not depend on what the gfx1151 apply above left behind
    // (the four batch-stack rows are unset too: they are out of the table since the 12-13 mortar crash, and a leaked
    // setting of one must not change what the apply sets).
    for (const char* k : {"SAGUARO_GDN_HEAD", "SAGUARO_GDN_PP", "SAGUARO_GDN_CONVL2", "SAGUARO_GDN_NOY", "SAGUARO_CVEC_FUSE",
                          "SAGUARO_Q8_PACKED", "SAGUARO_CKPT_POOL", "SAGUARO_SLOT_CKPT_MOVE", "SAGUARO_SLOT_COPY_DIRECT",
                          "SAGUARO_SLOT_COPY_BATCHSYNC"})
        unset(k);
    CHECK(apply_arch_defaults("gfx1201", false).size() == 6);
    CHECK(apply_arch_defaults("gfx1103", false).empty());   // integrated == false: a mixed box (iGPU + dGPU) keeps the old defaults
    for (const char* k : five) CHECK(std::getenv(k) == nullptr);
    put("SAGUARO_HC_UPMIX", "0");
    const auto on = apply_arch_defaults("gfx1103", true);
    CHECK(on.size() == 4);
    for (const char* k : {"SAGUARO_HIP_WMMA", "SAGUARO_PF_GEMM", "SAGUARO_PA_FAST", "SAGUARO_SELECT_WMMA"})
        CHECK(std::getenv(k) != nullptr && std::string(std::getenv(k)) == "1");
    CHECK(std::getenv("SAGUARO_HC_UPMIX") != nullptr && std::string(std::getenv("SAGUARO_HC_UPMIX")) == "0");
    for (const char* k : five) unset(k);
    unset("SAGUARO_IGPU_PROMPT_SET");
    // 021-minipc: UMA mode is NOT a default (slower, resets not fixed): off with nothing asked; the logic below runs with on=true
    CHECK(!kIgpuUmaArenaDefaultOn);
    CHECK(!igpu_uma_arena_default("gfx1103", true, false));
    // 021-minipc: UMA mode (the expert arena stays unregistered) is chosen for the Radeon 780M only: gfx1103 + integrated + not Windows
    unset("SAGUARO_UMA_REGISTER");
    CHECK(igpu_uma_arena_default("gfx1103", true, false, true));
    CHECK(igpu_uma_arena_default("gfx1103:sramecc-:xnack-", true, false, true));
    CHECK(!igpu_uma_arena_default("gfx1103", true, true, true));      // Windows: not measured
    CHECK(!igpu_uma_arena_default("gfx1103", false, false, true));    // a gfx1103 that is not integrated
    for (const char* g : {"gfx1150", "gfx1151", "gfx1152", "gfx1100", "gfx1101", "gfx1200", "gfx1201", "gfx1030", "gfx11030", "", "gfx90a"})
        CHECK(!igpu_uma_arena_default(g, true, false, true));
    // 0.2.1.2: Strix Halo on Windows is unregistered by default (on or off), nothing else on Windows; Linux gfx1151 unchanged
    CHECK(igpu_uma_arena_default("gfx1151", true, true));
    CHECK(igpu_uma_arena_default("gfx1151:sramecc+:xnack-", true, true));
    CHECK(!igpu_uma_arena_default("gfx1151", false, true));           // not integrated
    CHECK(!igpu_uma_arena_default("gfx1151", true, false));           // Linux
    for (const char* g : {"gfx1150", "gfx1152", "gfx1103", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201", "gfx1030", "", "gfx90a"})
        CHECK(!igpu_uma_arena_default(g, true, true));
    CHECK(!igpu_uma_arena_default(nullptr, true, true));
    put("SAGUARO_UMA_REGISTER", "1");
    CHECK(!igpu_uma_arena_default("gfx1151", true, true));
    unset("SAGUARO_UMA_REGISTER");
    CHECK(!igpu_uma_arena_default(nullptr, true, false, true));
    put("SAGUARO_UMA_REGISTER", "1");
    CHECK(!igpu_uma_arena_default("gfx1103", true, false, true));     // the user registers the arena as before
    unset("SAGUARO_UMA_REGISTER");
    // both platforms: no Windows guard on the iGPU set (the owner wants it there too; untested on Windows is only said in the log)
    std::printf(fails ? "arch_defaults_test: %d FAILED\n" : "arch_defaults_test: OK\n", fails);
    return fails ? 1 : 0;
}
