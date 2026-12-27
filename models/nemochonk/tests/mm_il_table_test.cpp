// models/nemochonk/tests/mm_il_table_test.cpp - the GEMV rows-a-warp tables off card (PLAN-nc-speed-mmvq's
// parity test, the CPU side): prints every card's map - which rows a warp the family's decode GEMVs take per
// (card key, quant type, row count, n_out class) - and pins the invariants, so a wrong cell or gate shows up
// without a card.  The answers are the launchers' own: kernels/mm_il_table.hpp's tables and lookup (mm.cu's
// mm / mm_q8_multi and moe_gpu.cu's launch_gemv ask gemv_rows with their card's key) - QFN's
// arch_kernel_map_test's pattern (engines/qfn/src/kernels/arch_kernel_map_test.cpp), the tables' home being
// the port of QFN's mmvq_il_table.hpp (docs/MMVQ_IL_TABLE.md:9-16).
//
// Each scenario re-runs this binary with its own environment (the switch and the env rows are read-once
// statics, as in the engine - arch_kernel_map_test's pattern).  No card, no GPU.
#include "nemochonk/kernels/mm_il_table.hpp"

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <string>
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>   // the scenario re-runs fork / execv this binary (read-once statics need a fresh process)
#endif

namespace {
int fails = 0, checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

namespace il = nemochonk::kernels::il_table;

// the card keys the tables carry, and the cards / answers that must take the old dispatch
struct Arch {
    int cc;
    const char* card;
};
const Arch kArchs[] = {
    {75, "Tesla T4 (sm_75)"},
    {61, "Tesla P40 (sm_61)"},
    {1201, "RX 9070 XT (gfx1201)"},
};
const int kNoTable[] = {0, 60, 70, 86, 89, 90, 100, 120};   // the fake's / a cardless query's 0, and every
                                                             // card without a table yet: the old dispatch
// the n_out classes' representatives: the k / v projections' 256 and the experts' down / the latent's 768,
// the 3072 outputs, the experts' up's 4096, qkv-shaped 10240, the dense FFN's 12288, the head's 262144
const int kNOut[] = {256, 768, 3072, 4096, 10240, 12288, 262144};
// the row counts the GEMV family takes (its 8-row cap), by rows class
const int kRows[] = {1, 2, 3, 4, 5, 8};

// one line per (quant type): the rows a warp per row count, one n_out class's representatives; 0 = the old
// fixed dispatch
void print_type_map(int cc) {
    for (int type : {il::kTypeQ8_0, il::kTypeMXFP4}) {
        std::printf("  type %-2d (%s):", type, type == il::kTypeQ8_0 ? "Q8_0 " : "MXFP4");
        for (int rows : kRows) {
            std::printf("  r%d:", rows);
            for (int no : kNOut) std::printf(" %d", il::rows_for(cc, type, rows, no));
        }
        std::printf("\n");
    }
}

void print_arch(const Arch& a) {
    std::printf("\ncc %-4d %s - GEMV tables %s\n", a.cc, a.card,
                il::rows_for(a.cc, il::kTypeQ8_0, 1, 3072) != 0 || il::rows_for(a.cc, il::kTypeMXFP4, 1, 768) != 0
                    ? "on"
                    : "none - the old fixed dispatch");
    print_type_map(a.cc);
}

// the old dispatch's own choice, the tables' defaults must equal it (mm.cu:417-427 / :489-495's rows 1 / 4 /
// 8 by the row count; moe_gpu.cu:1106-1119's stage rule on the two published expert shapes)
int old_q8_rows(int rows) { return rows <= 1 ? 1 : rows <= 4 ? 4 : 8; }

void scenario_on() {
    std::printf("mm_il_table[on]: NEMOCHONK_MMVQ_IL=1 - the table path, the switch's on arm\n");
    std::printf("  rows a warp per (quant type, row count, n_out class rep); 0 = the old fixed dispatch\n");
    std::printf("  n_out reps: 256 / 768 / 3072 / 4096 / 10240 / 12288 / 262144\n");
    for (const Arch& a : kArchs) print_arch(a);
    std::printf("\ncards without a table - the old fixed dispatch (the fake's / a cardless query's 0 included):\n");
    for (int cc : kNoTable) {
        std::printf("cc %-4d:", cc);
        print_type_map(cc);
    }

    // the cells: every card's table answers, and the experts' cells are the stage kernel's on the published
    // shapes (the up's 4096 outputs 4 rows, the down's 768 outputs 2 - c85644154's measured shapes)
    for (const Arch& a : kArchs) {
        check(il::rows_for(a.cc, il::kTypeQ8_0, 1, 3072) == 1 && il::rows_for(a.cc, il::kTypeQ8_0, 3, 256) == 4 &&
                  il::rows_for(a.cc, il::kTypeQ8_0, 6, 262144) == 8,
              "Q8_0: 1 / 4 / 8 rows a warp by the row count, every n_out class");
        check(il::rows_for(a.cc, il::kTypeMXFP4, 1, 4096) == 4 && il::rows_for(a.cc, il::kTypeMXFP4, 1, 768) == 2,
              "MXFP4: the up's 4096 outputs 4 rows a warp, the down's 768 2 (the stage kernel's shapes)");
        check(il::rows_for(a.cc, il::kTypeMXFP4, 1, 3072) == 0 && il::rows_for(a.cc, il::kTypeMXFP4, 2, 4096) == 0,
              "MXFP4: no other n_out class and no 2-8-row class has a cell (the old stage dispatch)");
    }
    // a card without a table takes the old dispatch (the fake's 0 included), and so does an unknown type
    for (int cc : kNoTable)
        check(il::rows_for(cc, il::kTypeQ8_0, 1, 3072) == 0 && il::rows_for(cc, il::kTypeMXFP4, 1, 768) == 0,
              "a card without a table (the old dispatch's cards, the fake included) takes 0");
    check(il::rows_for(75, 12, 1, 3072) == 0 && il::rows_for(75, 99, 1, 3072) == 0,
          "an unknown type (Q4_K, a typo) takes 0");

    // the class boundaries: QFN's five n_out classes (mmvq_il_table.hpp:241) and the family's rows classes
    check(il::n_out_class(2047) == 0 && il::n_out_class(2048) == 1 && il::n_out_class(4095) == 1 &&
              il::n_out_class(4096) == 2 && il::n_out_class(8191) == 2 && il::n_out_class(8192) == 3 &&
              il::n_out_class(12287) == 3 && il::n_out_class(12288) == 4 && il::n_out_class(262144) == 4,
          "the n_out classes break at 2048 / 4096 / 8192 / 12288 (QFN's five)");
    check(il::rows_class(0) == -1 && il::rows_class(1) == 0 && il::rows_class(2) == 1 && il::rows_class(4) == 1 &&
              il::rows_class(5) == 2 && il::rows_class(8) == 2 && il::rows_class(9) == -1,
          "the rows classes: 1 / 2-4 / 5-8, and -1 past the GEMV family's 8-row cap");

    // the dispatcher's rule on the defaults: the tables' rows equal the old dispatch's choice everywhere on
    // the published shapes - the port changes no bits by default (docs/MMVQ_IL_TABLE.md:6-8's rule)
    for (const Arch& a : kArchs) {
        for (int rows : kRows)
            check(il::gemv_rows(a.cc, il::kTypeQ8_0, rows, 3072) == old_q8_rows(rows),
                  "Q8_0: the table's rows equal the old dispatch's on every row count");
        check(il::gemv_rows(a.cc, il::kTypeMXFP4, 1, 4096) == 4 && il::gemv_rows(a.cc, il::kTypeMXFP4, 1, 768) == 2,
              "MXFP4: the published up / down shapes keep the stage kernel's rows");
    }
    check(il::gemv_rows(0, il::kTypeQ8_0, 1, 3072) == 0 && il::gemv_rows(75, il::kTypeQ8_0, 9, 3072) == 0,
          "a card without a table and rows past the cap take the old dispatch (0)");

    // the tune hook (QFN's native_mmvq_il_tune): it wins over the table, and an invalid forcing falls back
    il::il_tune(il::kTypeQ8_0, 4);
    check(il::gemv_rows(75, il::kTypeQ8_0, 1, 3072) == 4, "the tune hook forces 4 rows a warp at one row");
    check(il::rows_for(75, il::kTypeQ8_0, 1, 3072) == 1, "rows_for stays the pure table (the tune hook is the launcher's)");
    il::il_tune(il::kTypeQ8_0, 2);   // 2 is no dense GEMV instantiation
    check(il::gemv_rows(75, il::kTypeQ8_0, 1, 3072) == 0, "a tuned 2 (no kernel) falls back to the old dispatch");
    il::il_tune(il::kTypeQ8_0, 8);
    check(il::gemv_rows(75, il::kTypeQ8_0, 1, 3072) == 8 && il::gemv_rows(75, il::kTypeQ8_0, 5, 3072) == 8,
          "a tuned 8 covers one row and five");
    il::il_tune(il::kTypeQ8_0, 0);
    check(il::gemv_rows(75, il::kTypeQ8_0, 1, 3072) == 1, "tune 0: back to the table");
    il::il_tune(il::kTypeMXFP4, 1);
    check(il::gemv_rows(75, il::kTypeMXFP4, 1, 768) == 1, "the experts' tune 1: the per-row kernel");
    il::il_tune(il::kTypeMXFP4, 8);   // 8 is no rows-kernel RPW
    check(il::gemv_rows(75, il::kTypeMXFP4, 1, 768) == 0, "a tuned 8 (no MXFP4 kernel) falls back to the old dispatch");
    il::il_tune(il::kTypeMXFP4, 0);

    // the Q8_0 rows-cover guard: a cell that does not cover the call's rows falls back (a retune cannot drop
    // rows - the kernel's `if (r >= rows) break`, mm.cu:237)
    check(il::rows_valid(il::kTypeQ8_0, 4, 5) == false && il::rows_valid(il::kTypeQ8_0, 8, 5) == true &&
              il::rows_valid(il::kTypeQ8_0, 1, 2) == false && il::rows_valid(il::kTypeQ8_0, 0, 5) == true,
          "rows_valid: a Q8_0 cell covers the rows or is refused; 0 (old) always is");
    check(il::rows_valid(il::kTypeMXFP4, 4, 1) == true && il::rows_valid(il::kTypeMXFP4, 2, 1) == true &&
              il::rows_valid(il::kTypeMXFP4, 1, 1) == true && il::rows_valid(il::kTypeMXFP4, 8, 1) == false,
          "rows_valid: the MXFP4 cells are 1 / 2 / 4 (the per-row kernel and the rows kernel's RPW)");
}

void scenario_unset() {
    std::printf("mm_il_table[unset]: nothing set - the rc1 path: the old fixed-geometry kernels everywhere\n");
    check(!il::il_on(), "the switch reads off with nothing set (the rc2 default)");
    for (const Arch& a : kArchs)
        for (int rows : kRows) {
            check(il::gemv_rows(a.cc, il::kTypeQ8_0, rows, 3072) == 0, "Q8_0: the old dispatch with nothing set");
            check(il::gemv_rows(a.cc, il::kTypeMXFP4, rows, 768) == 0, "MXFP4: the old dispatch with nothing set");
        }
    il::il_tune(il::kTypeQ8_0, 8);
    il::il_tune(il::kTypeMXFP4, 4);
    check(il::gemv_rows(75, il::kTypeQ8_0, 1, 3072) == 0 && il::gemv_rows(61, il::kTypeMXFP4, 1, 4096) == 0,
          "the tune hook cannot force a kernel past the switch (QFN's arch gate's shape, native_mmvq.cu:3523-3528)");
    il::il_tune(il::kTypeQ8_0, 0);
    il::il_tune(il::kTypeMXFP4, 0);
    // the tables still answer - the switch is the launchers' gate, the other layer (arch_kernel_map_test's off)
    check(il::rows_for(75, il::kTypeQ8_0, 1, 3072) == 1 && il::rows_for(1201, il::kTypeMXFP4, 1, 768) == 2,
          "rows_for still answers with the switch off (the launchers are the ones that decline)");
}

void scenario_off() {
    std::printf("mm_il_table[off]: NEMOCHONK_MMVQ_IL=0 - the one switch forces the old kernels everywhere\n");
    check(!il::il_on(), "the switch reads off");
    for (const Arch& a : kArchs)
        for (int rows : kRows) {
            check(il::gemv_rows(a.cc, il::kTypeQ8_0, rows, 3072) == 0, "Q8_0: the old dispatch with the switch off");
            check(il::gemv_rows(a.cc, il::kTypeMXFP4, rows, 768) == 0, "MXFP4: the old dispatch with the switch off");
        }
    il::il_tune(il::kTypeQ8_0, 8);
    il::il_tune(il::kTypeMXFP4, 4);
    check(il::gemv_rows(75, il::kTypeQ8_0, 1, 3072) == 0 && il::gemv_rows(61, il::kTypeMXFP4, 1, 4096) == 0,
          "the tune hook cannot force a kernel past the switch (QFN's arch gate's shape, native_mmvq.cu:3523-3528)");
    il::il_tune(il::kTypeQ8_0, 0);
    il::il_tune(il::kTypeMXFP4, 0);
    // the tables still answer - the switch is the launchers' gate, the other layer (arch_kernel_map_test's off)
    check(il::rows_for(75, il::kTypeQ8_0, 1, 3072) == 1 && il::rows_for(1201, il::kTypeMXFP4, 1, 768) == 2,
          "rows_for still answers with the switch off (the launchers are the ones that decline)");
}

void scenario_envrow() {
    std::printf("mm_il_table[envrow]: NEMOCHONK_MMVQ_IL_ROWS - the no-rebuild override, every card\n");
    // the override's rows apply to every n_out class, on every card - even where the card's table says 0
    // or the card has no table (QFN's envrow scenario, arch_kernel_map_test's scenario_envrow)
    check(il::rows_for(75, il::kTypeQ8_0, 1, 3072) == 4 && il::rows_for(61, il::kTypeQ8_0, 1, 256) == 4 &&
              il::rows_for(0, il::kTypeQ8_0, 1, 3072) == 4,
          "the override applies on every card, the tableless included");
    check(il::rows_for(75, il::kTypeMXFP4, 1, 768) == 4 && il::rows_for(1201, il::kTypeMXFP4, 1, 262144) == 4,
          "the MXFP4 override's row applies to every n_out class");
    check(il::rows_for(75, il::kTypeQ8_0, 3, 3072) == 1, "the override's 2-4-row row applies");
    check(il::rows_for(75, il::kTypeQ8_0, 5, 3072) == 8 && il::rows_for(61, il::kTypeMXFP4, 2, 768) == 0,
          "the rows classes the override does not name keep their table's rows");
    check(il::gemv_rows(75, il::kTypeQ8_0, 1, 3072) == 4, "the dispatcher takes the override's row");
    // the rows-cover guard through the override: a 1 for the 2-4-row class does not cover the rows
    check(il::gemv_rows(75, il::kTypeQ8_0, 3, 3072) == 0,
          "an override that does not cover the rows falls back to the old dispatch");
    // a value outside 0/1/2/4/8 is refused by the parser (its stderr note): the 9s entry for type 12 is
    // gone, so the unknown type still answers 0
    check(il::rows_for(75, 12, 1, 3072) == 0, "an entry with a 9 is refused by the parser");
}

void scenario_envbad() {
    std::printf("mm_il_table[envbad]: malformed and unusable NEMOCHONK_MMVQ_IL_ROWS entries are ignored\n");
    // "8:x..." does not parse, "8:0:1,1" is short, "39:0:8..." parses but no MXFP4 kernel takes an 8
    check(il::rows_for(75, il::kTypeQ8_0, 1, 3072) == 1 && il::rows_for(75, il::kTypeQ8_0, 3, 3072) == 4,
          "the two bad type-8 entries changed nothing (the tables answer)");
    check(il::rows_for(75, il::kTypeMXFP4, 1, 768) == 8, "the 8 entry parses (the parser takes 0/1/2/4/8)");
    check(il::gemv_rows(75, il::kTypeMXFP4, 1, 768) == 0,
          "an 8 for the experts (no rows kernel takes it) falls back to the old dispatch");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {   // a scenario run: the environment was set by the parent before exec
        const std::string s = argv[1];
        if (s == "unset") scenario_unset();
        else if (s == "on") scenario_on();
        else if (s == "off") scenario_off();
        else if (s == "envrow") scenario_envrow();
        else if (s == "envbad") scenario_envbad();
        else {
            std::fprintf(stderr, "unknown scenario: %s\n", s.c_str());
            return 2;
        }
        std::printf("mm_il_table[%s]: %s (%d checks)\n", s.c_str(), fails ? "FAIL" : "OK", checks);
        return fails ? 1 : 0;
    }

#if !defined(_WIN32)   // (the scenario re-run is fork / execv - POSIX-only; the Windows build does not compile
    // the tests - MAYA_BUILD_TESTS=OFF on every Windows path - and the re-run stays out of its reach)
    struct Case {
        const char* name;
        const char* il;      // NEMOCHONK_MMVQ_IL, or nullptr to unset
        const char* envrow;  // NEMOCHONK_MMVQ_IL_ROWS, or nullptr to unset
    };
    const Case cases[] = {
        {"unset", nullptr, nullptr},
        {"on", "1", nullptr},
        {"off", "0", nullptr},
        {"envrow", "1", "8:0:4,4,4,4,4;39:0:4,4,4,4,4;8:1:1,1,1,1,1;12:0:9,9,9,9,9"},
        {"envbad", "1", "8:x:1,1,1,1,1;8:0:1,1;39:0:8,8,8,8,8"},
    };
    for (const char* v : {"NEMOCHONK_MMVQ_IL", "NEMOCHONK_MMVQ_IL_ROWS"}) unsetenv(v);

    int rc = 0;
    for (const Case& c : cases) {
        const pid_t pid = fork();
        if (pid == 0) {
            if (c.il) setenv("NEMOCHONK_MMVQ_IL", c.il, 1);
            if (c.envrow) setenv("NEMOCHONK_MMVQ_IL_ROWS", c.envrow, 1);
            char* args[] = {const_cast<char*>("mm_il_table_test"), const_cast<char*>(c.name), nullptr};
#if defined(__APPLE__)
            char self[4096];
            uint32_t n = sizeof self;
            if (_NSGetExecutablePath(self, &n) == 0) execv(self, args);
#else
            execv("/proc/self/exe", args);   // the kernel resolves the running binary's own path
#endif
            _exit(3);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::fprintf(stderr, "scenario %s FAILED (rc %d)\n", c.name, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
            ++rc;
        }
    }
    std::printf(rc ? "mm_il_table_test: %d scenario(s) FAILED\n" : "mm_il_table_test: OK\n", rc);
    return rc ? 1 : 0;
#else
    std::printf("mm_il_table_test: the scenario re-run needs fork / execv (POSIX); this build has none\n");
    return 0;
#endif
}