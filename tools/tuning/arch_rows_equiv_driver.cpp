// tools/tuning/arch_rows_equiv_driver.cpp - the equivalence proof's harness (PLAN-p6-arch-rows:
// "The resolved value for EVERY (arch, key) pair must be identical before and after").
//
// tools/tuning/arch_rows_equiv.py compiles this driver twice - once over the pre-change lookups
// (extracted from git at the pinned base revision) and once over the tree's - runs both over the
// same enumeration and compares their stdout byte for byte.  The driver prints, per pass:
//
//   PASS <label>                       the environment state (default / an off switch =0 / =1 /
//                                      SAGUARO_EMULATE_CC)
//   NV <major> <minor>                 nv_default_env's resolved pairs (engines/qfn/src/core/
//                                      nv_defaults.cpp), one "  KEY = VALUE" line per pair
//   DS4C <major> <minor>               ds4_default_env's compute-capability shape
//   HIP <name>                         arch_default_env's (the gcnArchName shape, feature suffix out)
//   IGPU+ <name> / IGPU- <name>        igpu_default_env's, integrated / discrete
//   DS4H <name>                        ds4_default_env's gcnArchName shape
//
// The enumeration (the plan's "sm_60..sm_120, gfx906..gfx1201, Metal"): every compute capability
// 6.0..12.9 (a superset of sm_60..sm_120), every gcnArchName AMD ships from gfx900 to gfx1201 plus
// the feature-suffixed forms of the table targets plus the over-match traps ("gfx12010" and
// friends), and the Metal-ish inputs (the apple classes, empty, null - a Metal device resolves no
// row, as today).  Every pass's dump is the full enumeration, so the comparison covers every key
// the tables resolve anywhere, in order.
//
// The driver calls only the *_default_env lookups - never the apply* functions (they set the
// environment and print) - so it has no side effects beyond stdout.
#include "saguaro_qfn/core/nv_defaults.hpp"
#include "saguaro_qfn/core/arch_defaults.hpp"
#include "ds4_arch_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

// The tables' off switches (the rows' off_switch fields, runtime/tuning/*.toml): each is walked =0
// (the row off) and =1 (as today's off() / literal reads treat it - not the off value).
const char* kOffSwitches[] = {
    "SAGUARO_SM86_PERF", "SAGUARO_SM60_PERF", "SAGUARO_SM75_STACK", "SAGUARO_SM61_DEFAULTS",
    "SAGUARO_GFX12_DEFAULTS", "SAGUARO_GFX1151_DEFAULTS",
    "SAGUARO_IGPU_DEFAULTS", "SAGUARO_IGPU_PROMPT_SET",
    "SAGUARO_DS4_SM61_DEFAULTS", "SAGUARO_DS4_SM75_DEFAULTS", "SAGUARO_DS4_GFX12_DEFAULTS",
};

// Every gcnArchName the enumeration walks: the AMD parts from gfx900 to gfx1201, the table targets'
// feature-suffixed forms, the over-match traps, and the Metal-ish inputs (no row matches any of
// them - the Metal half of the plan's enumeration).
const char* kHipNames[] = {
    "gfx900", "gfx902", "gfx904", "gfx906", "gfx908", "gfx90a", "gfx90c",
    "gfx940", "gfx941", "gfx942",
    "gfx1010", "gfx1011", "gfx1012", "gfx1013", "gfx1021", "gfx1022",
    "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036",
    "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152",
    "gfx1200", "gfx1201",
    "gfx1103:sramecc-:xnack-", "gfx1151:sramecc-:xnack-", "gfx1151:sramecc+:xnack-",
    "gfx1200:sramecc-:xnack-", "gfx1201:sramecc-:xnack-", "gfx1201:sramecc+:xnack-",
    "gfx11030", "gfx11510", "gfx12010", "gfx9060",
    "apple7", "apple8", "apple9", "M1", "M2", "M3", "M4",
    "", nullptr,
};

void unset_all() {
    for (const char* k : kOffSwitches) unsetenv(k);
    unsetenv("SAGUARO_EMULATE_CC");
}

void dump_vec(const char* tag, int m, int n, const std::vector<std::pair<std::string, std::string>>& t) {
    std::printf("%s %d %d\n", tag, m, n);
    for (const auto& kv : t) std::printf("  %s = %s\n", kv.first.c_str(), kv.second.c_str());
}

void dump_ptr(const char* tag, const char* g, const std::vector<std::pair<std::string, std::string>>& t) {
    std::printf("%s %s\n", tag, g ? g : "(null)");
    for (const auto& kv : t) std::printf("  %s = %s\n", kv.first.c_str(), kv.second.c_str());
}

void dump_all() {
    // The CUDA shapes: every compute capability 6.0..12.9 (sm_60..sm_129, a superset of the plan's
    // sm_60..sm_120); the lookups resolve every one of them, the tables only the four with rows.
    for (int m = 6; m <= 12; ++m)
        for (int n = 0; n <= 9; ++n) {
            dump_vec("NV", m, n, strata::core::nv_default_env(m, n));
            dump_vec("DS4C", m, n, maya::ds4::ds4_default_env(m, n));
        }
    // The HIP shapes: every name above, through every gcnArchName lookup.
    for (const char* g : kHipNames) {
        dump_ptr("HIP", g, strata::core::arch_default_env(g));
        dump_ptr("IGPU+", g, strata::core::igpu_default_env(g, true));
        dump_ptr("IGPU-", g, strata::core::igpu_default_env(g, false));
        dump_ptr("DS4H", g, maya::ds4::ds4_default_env(g));
    }
}

}  // namespace

int main() {
    // The default pass: every switch and the emulation unset.
    unset_all();
    std::printf("PASS default\n");
    dump_all();
    // The off-switch passes: each switch alone =0, then alone =1 (the others unset).
    for (const char* k : kOffSwitches) {
        unset_all();
        setenv(k, "0", 1);
        std::printf("PASS %s=0\n", k);
        dump_all();
        unset_all();
        setenv(k, "1", 1);
        std::printf("PASS %s=1\n", k);
        dump_all();
    }
    // The emulated-compute-capability passes: SAGUARO_EMULATE_CC folds every query onto one card
    // (emulate.hpp); both lookups take the folded cc through the same table.
    for (const char* v : {"75", "86"}) {
        unset_all();
        setenv("SAGUARO_EMULATE_CC", v, 1);
        std::printf("PASS EMULATE_CC=%s\n", v);
        dump_all();
    }
    return 0;
}