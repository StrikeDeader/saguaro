// src/kernels/arch_kernel_map_test.cpp - the kernel the decode path picks per (compute capability, quant type,
// path), printed for the cards the arch-nv-gating plan names - 6.0, 6.1, 7.0, 7.5, 8.6, 8.9, 12.0 (and 12.0's
// 80+-SM refinement, 1201) - and pinned: a wrong gate shows up here without a card.
//
// The answers are the engine's own: saguaro_qfn/kernels/mmvq_il_table.hpp's tables and lookup (native_mmvq.cu launches
// with them, il_arch_ok asks its arch_allowed) and saguaro_qfn/core/nv_defaults.cpp's exact-switch tables.  The mma /
// BF16 gates of docs/ARCH-NV-GATING.md sections 1-3 are __CUDA_ARCH__ conditions inside the kernels, not table
// lookups, so they are inventoried there, not printed here.
//
// Each scenario re-runs this binary with its own environment (the table switches are read-once statics, as in the
// engine - sm75_series_test's pattern).
#include "saguaro_qfn/core/compiled_geo.hpp"
#include "saguaro_qfn/core/nv_defaults.hpp"
#include "saguaro_qfn/kernels/mmvq_il_table.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++fails; }
}

namespace il = strata::kernels::il_table;

const int kTypes[] = {23, 12, 13, 14, 11, 8};
const char* kTypeNames[] = {"IQ4_XS", "Q4_K ", "Q5_K ", "Q6_K ", "Q3_K ", "Q8_0 "};
// the table's five n_out classes' representatives: the keys' 512, the output projections' 2560, the gate
// projection's 6144, qkv's 10240, the queries' 12288+ (the head's 248320)
const int kNOut[] = {512, 2560, 6144, 10240, 12288};

struct Arch {
    int cc;            // the table key (1201 is il_cc's refinement of a 12.0 card with 80+ SMs)
    int major, minor;  // the card's compute capability, for arch_allowed and the nv-defaults table
    const char* card;
};
const Arch kArchs[] = {
    {60, 6, 0, "Tesla P100 (Pascal GP100)"},
    {61, 6, 1, "Tesla P40 (Pascal GP102, native dp4a)"},
    {70, 7, 0, "V100-SXM2 (Volta)"},
    {75, 7, 5, "RTX 2080 Ti / T4 (Turing)"},
    {86, 8, 6, "RTX A4000 / 3060 (Ampere)"},
    {89, 8, 9, "Ada (no card measured: the shared table)"},
    {120, 12, 0, "RTX 5070 (Blackwell, 48 SMs)"},
    {1201, 12, 0, "RTX PRO 5000 (Blackwell, 80+ SMs - il_cc's refinement)"},
};

// one line per (quant type): the rows a warp at 2/3/4 columns, one column, and 5 columns, each by the five n_out
// classes; 0 = native_mmvq's kernels.  6..8 columns read the wide tables' r[1..3].
void print_type_map(int cc) {
    const int cols[] = {2, 3, 4, 1, 5};
    for (int t = 0; t < 6; ++t) {
        std::printf("  %s (%2d):", kTypeNames[t], kTypes[t]);
        for (int nc : cols) {
            std::printf("  n%d:", nc);
            for (int no : kNOut) std::printf(" %d", il::rows_for(cc, kTypes[t], nc, no));
        }
        std::printf("\n");
    }
}

void print_arch(const Arch& a) {
    std::printf("\ncc %-4d %s - IL path %s\n", a.cc, a.card,
                il::arch_allowed(a.major, a.minor) ? "on" : "OFF (the card's switch) - native_mmvq's kernels");
    const auto t = strata::core::nv_default_env(a.major, a.minor);
    std::printf("  nv-defaults (%zu):", t.size());
    for (const auto& kv : t) std::printf(" %s=%s", kv.first.c_str(), kv.second.c_str());
    std::printf("\n");
    print_type_map(a.cc);
}

void scenario_default() {
    std::printf("arch_kernel_map[default]: the interleaved decode kernels' map, default environment\n");
    std::printf("  rows a warp per (quant type, columns, n_out class); 0 = native_mmvq's kernels\n");
    std::printf("  n_out class reps: 512 / 2560 / 6144 / 10240 / 12288+;  n1 = one column, n5 = 5 columns\n");
    for (const Arch& a : kArchs) print_arch(a);

    // the launch gate: sm_80+ always, Volta / Turing / Pascal per their switches
    check(il::arch_allowed(6, 0) && il::arch_allowed(6, 1), "Pascal takes the IL kernels (SAGUARO_SM60_TABLE / SAGUARO_SM61_TABLE)");
    check(il::arch_allowed(7, 0), "Volta takes them (SAGUARO_SM70_TABLE, PR 1401)");
    check(il::arch_allowed(7, 5), "Turing takes them (the sm_75 series)");
    check(il::arch_allowed(8, 6) && il::arch_allowed(8, 9) && il::arch_allowed(12, 0), "sm_80+ always");
    check(!il::arch_allowed(7, 2) && !il::arch_allowed(5, 0), "7.2 and 5.0 do not");

    // the tables: mmvq_il_parity's check_tables invariants, plus the cells that tell the tables apart
    check(il::rows_for(70, 14, 2, 2560) == 1 && il::rows_for(86, 14, 2, 2560) == 0,
          "the Volta and Ampere tables differ where they were measured to (Q6_K 2560x10240 at 2 columns)");
    check(il::rows_for(60, 14, 3, 12288) == 4 && il::rows_for(60, 23, 2, 512) == 0,
          "the P100 table is its own (Q6_K 12288 at 3 columns takes 4 rows; IQ4_XS 512 stays native)");
    bool same89 = true;
    for (int t : {23, 12, 13, 14})
        for (int nc : {2, 3, 4})
            for (int no : kNOut)
                same89 = same89 && il::rows_for(89, t, nc, no) == il::rows_for(86, t, nc, no);
    check(same89, "sm_89 (no card measured) takes the shared table, which sits between sm_86 and sm_120");
    check(il::rows_for(89, 11, 2, 512) == 0 && il::rows_for(86, 11, 2, 512) == 1,
          "Q3_K: sm_86 measured a row, the shared table has none (so sm_89 takes native_mmvq there)");
    check(il::rows_for(86, 99, 2, 512) == 0, "an unknown type takes native_mmvq");
    check(il::rows_for(86, 23, 0, 512) == 0 && il::rows_for(86, 23, 9, 512) == 0, "columns outside 1..8 take native_mmvq");
    check(il::rows_for(61, 23, 1, 12288) == 4 && il::rows_for(86, 11, 1, 2560) == 1 && il::rows_for(75, 14, 1, 248320) == 0,
          "one column: the P40's and the A4000's rows; Turing's head row only under Qwen4 (kQwen4 is off here)");
    check(il::rows_for(120, 23, 5, 2560) == 4 && il::rows_for(86, 23, 5, 2560) == 0 && il::rows_for(61, 8, 5, 12288) == 0,
          "5..8 columns: only sm_120 measured a table (sm_61's is Q8_0-only, off by default)");
    check(il::rows_for(1201, 23, 3, 6144) == 4 && il::rows_for(120, 23, 3, 6144) == 2,
          "1201 (a 12.0 card with 80+ SMs) takes kIlRows_120; a smaller one the shared table");
    check(il::rows_for(61, 8, 2, 2560) == 0 && il::rows_for(86, 8, 2, 2560) == 0,
          "Q8_0 IL is off by default everywhere (1.3.6's p40-nonfinite-136)");

    // Qwen4-35B-A3B's Turing tables (kQwen4 is read live, so the flip needs no re-exec)
    strata::geo::kQwen4 = true;
    check(il::rows_for(75, 14, 1, 248320) == 4, "Qwen4 on: the T4's Q6_K head takes 4 rows at one column");
    check(il::rows_for(75, 14, 2, 248320) == 2, "Qwen4 on: Turing's head class takes the Qwen4 table's 2 rows");
    strata::geo::kQwen4 = false;
    check(il::rows_for(75, 14, 2, 248320) == 1, "Qwen4 off: the plain Turing table's 1 row");

    // the exact-switch tables (nv_defaults.cpp)
    check(strata::core::nv_default_env(6, 0).size() == 8, "sm_60: the 148-nv P100 stack");
    check(strata::core::nv_default_env(6, 1).size() == 7,
          "sm_61: the two measured Pascal rows, the staged / decode-once expert family (KQ_SPLIT, EXPERT_V2K), the grouped dp4a expert kernel, TSUM and the side mixer (PR #22, SIDE_MIXER=2)");
    check(strata::core::nv_default_env(7, 0).empty(), "sm_70: no exact-switch table (its IL switch is SAGUARO_SM70_TABLE)");
    check(strata::core::nv_default_env(7, 5).size() == 9, "sm_75: the K1 stack");
    check(strata::core::nv_default_env(8, 6).size() == 9, "sm_86: the 148-nv Ampere stack");
    check(strata::core::nv_default_env(8, 9).empty() && strata::core::nv_default_env(12, 0).empty(),
          "sm_89 and sm_120: no exact-switch table yet");
}

void scenario_q8il() {
    std::printf("arch_kernel_map[q8il]: SAGUARO_SM61_Q8IL=1 - Q8_0 joins the interleaved family on sm_61\n");
    for (const Arch& a : kArchs) print_arch(a);
    check(il::rows_for(61, 8, 2, 2560) == 2 && il::rows_for(61, 8, 3, 12288) == 2 && il::rows_for(61, 8, 2, 512) == 0,
          "sm_61's Q8_0 rows: 2 rows a warp from n_out 2048 up, small matrices keep native_mmvq");
    check(il::rows_for(61, 8, 5, 12288) == 2, "the same at 5..8 columns (the verify window's batched rows)");
    check(il::rows_for(60, 8, 2, 2560) == 0 && il::rows_for(70, 8, 2, 2560) == 0 && il::rows_for(75, 8, 2, 2560) == 0 &&
              il::rows_for(86, 8, 2, 2560) == 0 && il::rows_for(120, 8, 2, 2560) == 0,
          "no other card has a Q8_0 row, switch or no switch");
    check(il::arch_allowed(6, 0) && il::arch_allowed(6, 1) && il::arch_allowed(7, 0) && il::arch_allowed(7, 5) &&
              il::arch_allowed(8, 6) && il::arch_allowed(12, 0),
          "the launch gate is untouched by the Q8_0 switch");
}

void scenario_off() {
    std::printf("arch_kernel_map[off]: SAGUARO_SM60_TABLE=0 SAGUARO_SM61_TABLE=0 SAGUARO_SM70_TABLE=0\n");
    for (const Arch& a : kArchs) print_arch(a);
    check(!il::arch_allowed(6, 0) && !il::arch_allowed(6, 1) && !il::arch_allowed(7, 0),
          "the three cards keep native_mmvq's kernels with their switches off");
    check(il::arch_allowed(7, 5) && il::arch_allowed(8, 6) && il::arch_allowed(12, 0),
          "Turing and sm_80+ are untouched by Pascal's / Volta's switches");
    check(il::rows_for(60, 14, 3, 12288) == 4 && il::rows_for(70, 14, 2, 2560) == 1,
          "the tables still answer - the launch gate (arch_allowed) is the other layer, and il_rows never sees it");
}

void scenario_envrow() {
    std::printf("arch_kernel_map[envrow]: SAGUARO_MMVQ_IL_ROWS=23:2:4,4,4,4,4 - one row overridden for every card\n");
    for (const Arch& a : kArchs) print_arch(a);
    check(il::rows_for(86, 23, 2, 512) == 4 && il::rows_for(86, 23, 2, 248320) == 4,
          "the override's row applies to every n_out class, on every card");
    check(il::rows_for(86, 23, 3, 6144) == 2, "columns the override does not name keep their table's rows");
    check(il::rows_for(60, 23, 2, 512) == 4, "even where the card's table says 0 (IQ4_XS 512 on the P100)");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {   // a scenario run: the environment was set by the parent before exec
        const std::string s = argv[1];
        if (s == "default") scenario_default();
        else if (s == "q8il") scenario_q8il();
        else if (s == "off") scenario_off();
        else if (s == "envrow") scenario_envrow();
        else { std::fprintf(stderr, "unknown scenario: %s\n", s.c_str()); return 2; }
        std::printf("arch_kernel_map[%s]: %s\n", s.c_str(), fails ? "FAIL" : "OK");
        return fails ? 1 : 0;
    }

    struct Case {
        const char* name;
        const char* q8il;    // SAGUARO_SM61_Q8IL, or nullptr to unset
        const char* off60;   // SAGUARO_SM60_TABLE
        const char* off61;   // SAGUARO_SM61_TABLE
        const char* off70;   // SAGUARO_SM70_TABLE
        const char* envrow;  // SAGUARO_MMVQ_IL_ROWS
    };
    const Case cases[] = {
        {"default", nullptr, nullptr, nullptr, nullptr, nullptr},
        {"q8il", "1", nullptr, nullptr, nullptr, nullptr},
        {"off", nullptr, "0", "0", "0", nullptr},
        {"envrow", nullptr, nullptr, nullptr, nullptr, "23:2:4,4,4,4,4"},
    };
    const char* vars[] = {"SAGUARO_EMULATE_CC", "SAGUARO_SM60_TABLE", "SAGUARO_SM61_TABLE", "SAGUARO_SM70_TABLE",
                          "SAGUARO_SM75_IL", "SAGUARO_SM75_PERF", "SAGUARO_SM75_STACK", "SAGUARO_SM86_PERF",
                          "SAGUARO_SM61_DEFAULTS", "SAGUARO_SM60_PERF", "SAGUARO_SM61_Q8IL", "SAGUARO_MMVQ_IL_ROWS",
                          "SAGUARO_MMVQ_IL_T1", "SAGUARO_MMVQ_IL_Q3K", "SAGUARO_MMVQ_IL_WIDE", "SAGUARO_MMVQ_IL_120"};
    for (const char* v : vars) unsetenv(v);

    int rc = 0;
    for (const Case& c : cases) {
        const pid_t pid = fork();
        if (pid == 0) {
            if (c.q8il) setenv("SAGUARO_SM61_Q8IL", c.q8il, 1);
            if (c.off60) setenv("SAGUARO_SM60_TABLE", c.off60, 1);
            if (c.off61) setenv("SAGUARO_SM61_TABLE", c.off61, 1);
            if (c.off70) setenv("SAGUARO_SM70_TABLE", c.off70, 1);
            if (c.envrow) setenv("SAGUARO_MMVQ_IL_ROWS", c.envrow, 1);
            char* args[] = {const_cast<char*>("arch_kernel_map_test"), const_cast<char*>(c.name), nullptr};
            execv("/proc/self/exe", args);   // the kernel resolves the running binary's own path
            _exit(3);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::fprintf(stderr, "scenario %s FAILED (rc %d)\n", c.name, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
            ++rc;
        }
    }
    std::printf(rc ? "arch_kernel_map_test: %d scenario(s) FAILED\n" : "arch_kernel_map_test: OK\n", rc);
    return rc ? 1 : 0;
}