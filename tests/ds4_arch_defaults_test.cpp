// tests/ds4_arch_defaults_test.cpp - the per-architecture defaults tables (src/ds4/ds4_arch_defaults.cpp;
// PLAN-ds4-arch-tables.md, Brief 2 of ref/REPORT-ds4-qfn-ideas.md): the table contents per arch, the
// user-wins rule and the off-switches.  QFN's engines/qfn/src/core/nv_defaults_test.cpp /
// arch_defaults_test.cpp's shape (host code only, no GPU, no CUDA - as tests/ds4_ep_test.cpp).
//
// The tables are empty today - every candidate's class is in ds4_arch_defaults.cpp's row comments, and
// which members are measured-exact per arch is the manager's per-arch card load's task (open question 3
// of ref/REPORT-ds4-qfn-ideas.md) - so what this pins is the mechanism: the per-arch dispatch (the two
// CUDA rows and the gfx12 row answer as keys, every other arch answers empty, the feature suffix out, no
// over-match), the off-switches (=0 / =1 / unset, one arch's never touching another's row), and the
// user-wins contract (apply sets nothing today and never touches a switch the user set).  When a member
// joins a table, the checks below grow a value check for it, the way nv_defaults_test.cpp pins sm_75's.
#include "../src/ds4/ds4_arch_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
}
void unset(const char* k) {
#if defined(_WIN32)
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
void put(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
// the compute capabilities with no table (sm_60 is refused by the engine, sm_70 is no arch we own a box
// of, and the rest are not ours): every one answers empty
const int kNoTable[][2] = {{6, 0}, {6, 2}, {7, 0}, {7, 2}, {8, 0}, {8, 6}, {8, 9}, {9, 0}, {10, 0}, {12, 0}};
}  // namespace

int main() {
    using maya::ds4::apply_ds4_defaults;
    using maya::ds4::ds4_default_env;
    for (const char* k : {"SAGUARO_DS4_SM61_DEFAULTS", "SAGUARO_DS4_SM75_DEFAULTS", "SAGUARO_DS4_GFX12_DEFAULTS"})
        unset(k);
    // CUDA: the two rows the engine owns are keys - empty today, the members wait for the card load
    check(ds4_default_env(6, 1).empty(), "sm_61 (P40): the table is a key and empty today");
    check(ds4_default_env(7, 5).empty(), "sm_75 (T4): the table is a key and empty today");
    for (const auto& cc : kNoTable) {
        const std::string what = "a compute capability with no table answers empty";
        check(ds4_default_env(cc[0], cc[1]).empty(), what.c_str());
    }
    // the off-switches: =0 turns a row off (empty either way today - what is pinned is that the switch
    // parses, adds nothing, and one arch's never touches another's row), =1 / unset leave it as it is
    put("SAGUARO_DS4_SM61_DEFAULTS", "0");
    check(ds4_default_env(6, 1).empty(), "sm_61 empty with SAGUARO_DS4_SM61_DEFAULTS=0");
    check(ds4_default_env(7, 5).empty(), "SAGUARO_DS4_SM61_DEFAULTS=0 leaves the sm_75 row alone");
    put("SAGUARO_DS4_SM61_DEFAULTS", "1");
    check(ds4_default_env(6, 1).empty(), "SAGUARO_DS4_SM61_DEFAULTS=1 changes nothing: the table is the default");
    unset("SAGUARO_DS4_SM61_DEFAULTS");
    put("SAGUARO_DS4_SM75_DEFAULTS", "0");
    check(ds4_default_env(7, 5).empty(), "sm_75 empty with SAGUARO_DS4_SM75_DEFAULTS=0");
    check(ds4_default_env(6, 1).empty(), "SAGUARO_DS4_SM75_DEFAULTS=0 leaves the sm_61 row alone");
    unset("SAGUARO_DS4_SM75_DEFAULTS");
    // HIP: the gfx12 row (the 9070 XT is gfx1201, the 9060 (XT) gfx1200), the feature suffix out and no
    // over-match ("gfx12010" is not a name); every other name answers empty
    for (const char* a : {"gfx1200", "gfx1201", "gfx1201:sramecc-:xnack-", "gfx1200:sramecc+:xnack-"})
        check(ds4_default_env(a).empty(), "the gfx12 row is a key and empty today");
    for (const char* a : {"gfx1100", "gfx1101", "gfx1103", "gfx1150", "gfx1151", "gfx1030", "gfx906", "gfx90a",
                          "gfx12010", ""})
        check(ds4_default_env(a).empty(), "a gcnArchName with no table answers empty");
    check(ds4_default_env(nullptr).empty(), "a null gcnArchName answers empty");
    put("SAGUARO_DS4_GFX12_DEFAULTS", "0");
    check(ds4_default_env("gfx1201").empty(), "gfx12 empty with SAGUARO_DS4_GFX12_DEFAULTS=0");
    put("SAGUARO_DS4_GFX12_DEFAULTS", "1");
    check(ds4_default_env("gfx1201").empty(), "SAGUARO_DS4_GFX12_DEFAULTS=1 changes nothing");
    unset("SAGUARO_DS4_GFX12_DEFAULTS");
    // apply: the tables empty today, so it sets nothing on any card and returns nothing - the shape the
    // plan's card check (greedy byte-compare vs off) verifies on the cards; and a switch the user set is
    // kept whatever it is (apply never touches what is set - here, a switch outside any table stays)
    put("SAGUARO_DS4_ROUTE_FUSE", "0");
    check(apply_ds4_defaults(6, 1).empty(), "apply on sm_61 sets nothing today");
    check(apply_ds4_defaults(7, 5).empty(), "apply on sm_75 sets nothing today");
    check(apply_ds4_defaults("gfx1201").empty(), "apply on gfx1201 sets nothing today");
    check(apply_ds4_defaults(8, 6).empty(), "apply on an arch with no table sets nothing");
    check(apply_ds4_defaults("gfx1151").empty(), "apply on an arch with no table sets nothing (HIP)");
    check(std::getenv("SAGUARO_DS4_ROUTE_FUSE") != nullptr && std::string(std::getenv("SAGUARO_DS4_ROUTE_FUSE")) == "0",
          "a switch the user set is kept, whatever it is");
    unset("SAGUARO_DS4_ROUTE_FUSE");
    std::printf(fails ? "ds4_arch_defaults_test: FAIL\n" : "ds4_arch_defaults_test: OK\n");
    return fails ? 1 : 0;
}