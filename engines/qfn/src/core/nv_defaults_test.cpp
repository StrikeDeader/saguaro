// src/core/nv_defaults_test.cpp - the per-architecture exact-switch tables (nv_defaults.cpp): sm_75's is the default
// since K1 (SAGUARO_SM75_STACK=0 turns it off), sm_61's holds the two measured Pascal rows, the staged / decode-once
// expert family and issue #16's grouped dp4a expert kernel (its off switch is SAGUARO_SM61_DEFAULTS=0;
// tools/card_tests/p40_sweep.sh fills the rest).
#include "saguaro_qfn/core/nv_defaults.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
}
bool has(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    for (const auto& kv : t)
        if (kv.first == k && kv.second == v) return true;
    return false;
}
}  // namespace

int main() {
    unsetenv("SAGUARO_EMULATE_CC");
    unsetenv("SAGUARO_SM75_STACK");
    const auto t = strata::core::nv_default_env(7, 5);   // K1: the live 4x T4 box's stack is now the sm_75 default
    check(has(t, "SAGUARO_KQ_SPLIT", "1") && has(t, "SAGUARO_EXPERT_V2K", "1") && has(t, "SAGUARO_SM75_Q8ROWS1", "1"),
          "sm_75 table is on by default and has the expert and Q8_0 switches");
    check(has(t, "SAGUARO_MMQ_DIRECT", "1"), "sm_75 table reads resident experts in place (SAGUARO_MMQ_DIRECT)");
    setenv("SAGUARO_SM75_STACK", "0", 1);
    check(strata::core::nv_default_env(7, 5).empty(), "sm_75 table empty with SAGUARO_SM75_STACK=0");
    setenv("SAGUARO_SM75_STACK", "1", 1);
    check(strata::core::nv_default_env(7, 5).size() == t.size(),
          "SAGUARO_SM75_STACK=1 changes nothing: the table is the default");
    unsetenv("SAGUARO_SM75_STACK");
    check(strata::core::nv_default_env(7, 0).empty(), "sm_70 untouched by the sm_75 table");
    check(!strata::core::nv_default_env(8, 6).empty(), "sm_86 table unchanged");

    // sm_61 (Tesla P40 / GTX 10): PATTN_SM60 (issue #4's measurement) and DENSE_F32 (issue #14's, the reporter's;
    // the manager's card A/B is the row's go), the staged / decode-once expert family (KQ_SPLIT, EXPERT_V2K - two of
    // the sm_75 table's expert rows; bitwise, dp4a, Qwen4's 2048 / 512 shape in their gates; the P40 A/B has each
    // switch off alone neutral on writing), and issue #16's grouped dp4a expert kernel
    // (SM61_EXPERT_GRP - P40 decode +4-5 %, the GPU parity's PASS at per-case relative L1 ~1e-7; not token-identical,
    // the summation order only).  SM75_Q8ROWS1 - the sm_75 table's third expert row - left this table in 1.3.11: the
    // same P40 A/B (issue #16's reporter, 2 x P40 Qwen4 Q8_0) has the rule off at +1.1 to +3.3 % writing, so the
    // table must NOT carry it (opt-in on sm_6x again: dev_class reads an explicit SAGUARO_SM75_Q8ROWS1=1 and the
    // Pascal twin SAGUARO_SM61_Q8ROWS1).  Its off switch SAGUARO_SM61_DEFAULTS=0 must be honoured, must not touch
    // sm_60's table, and must not make 6.0 answer as 6.1.
    unsetenv("SAGUARO_SM61_DEFAULTS");
    unsetenv("SAGUARO_SM60_PERF");
    check(!strata::core::nv_default_env(6, 0).empty(), "sm_60 table unchanged");
    {
        const auto t61 = strata::core::nv_default_env(6, 1);
        check(t61.size() == 7 && has(t61, "SAGUARO_SIDE_MIXER", "2") && has(t61, "SAGUARO_PATTN_SM60", "1") && has(t61, "SAGUARO_DENSE_F32", "1"),
              "sm_61 table: the Pascal prompt attention and the dense FP32 GEMMs");
        check(has(t61, "SAGUARO_KQ_SPLIT", "1") && has(t61, "SAGUARO_EXPERT_V2K", "1"),
              "sm_61 table: the staged / decode-once expert family (KQ_SPLIT, EXPERT_V2K)");
        check(!has(t61, "SAGUARO_SM75_Q8ROWS1", "1"),
              "sm_61 table: SM75_Q8ROWS1 is not a default (1.3.11: P40 Q8_0 A/B - the rule off gains +1.1 to +3.3 % writing)");
        check(has(t61, "SAGUARO_SM61_EXPERT_GRP", "1"),
              "sm_61 table: issue #16's grouped dp4a expert kernel (SM61_EXPERT_GRP)");
        check(has(t61, "SAGUARO_TSUM", "1"), "sm_61 table: the transposed warp sums (TSUM, issue #16's 1.3.11 A/B)");
    }
    check(has(strata::core::nv_default_env(6, 0), "SAGUARO_PATTN_SM60", "1"), "sm_60 table: the Pascal prompt attention");
    setenv("SAGUARO_SM61_DEFAULTS", "0", 1);
    check(strata::core::nv_default_env(6, 1).empty(), "sm_61 table empty with SAGUARO_SM61_DEFAULTS=0");
    check(!strata::core::nv_default_env(6, 0).empty(), "SAGUARO_SM61_DEFAULTS=0 leaves the sm_60 table alone");
    setenv("SAGUARO_SM61_DEFAULTS", "1", 1);
    check(strata::core::nv_default_env(6, 1).size() == 7, "sm_61 table back with SAGUARO_SM61_DEFAULTS=1");
    const auto t60 = strata::core::nv_default_env(6, 0);
    check(has(t60, "SAGUARO_ADAPT_NOWAIT", "1") && has(t60, "SAGUARO_GR_UP75", "1"),
          "sm_60 keeps its own stack while sm_61 has its Pascal rows and the expert family");
    unsetenv("SAGUARO_SM61_DEFAULTS");
    std::printf(fails ? "nv_defaults_test: FAIL\n" : "nv_defaults_test: OK\n");
    return fails ? 1 : 0;
}
