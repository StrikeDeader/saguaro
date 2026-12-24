// include/saguaro_qfn/kernels/mmvq_il_table.hpp - the interleaved (IL) decode kernels' rows-a-warp tables, their lookup,
// and the per-card switches that gate them (native_mmvq.cu's IL family).
//
// Moved verbatim out of native_mmvq.cu (the anonymous-namespace table region and the four card switches) into a pure
// header, so src/kernels/arch_kernel_map_test.cpp prints every architecture's map - which kernel the engine picks for
// which (compute capability, quant type, path) - without that card, and a wrong gate shows up off-card.  The launch
// side stays in native_mmvq.cu: native_mmvq_il_rows_for() is a thin delegate to rows_for(), and il_arch_ok() asks
// arch_allowed().  Nothing here includes CUDA: the tables are plain data and the switches plain getenv.
//
// Every entry is bitwise the same output as native_mmvq's kernels (mmvq_il_parity), so a table is only speed; each
// table is a card-measured fact - docs/MMVQ_IL_TABLE.md names each one's card and PR, and `mmvq_il_parity --bench
// --emit-table` prints a retune in the source form these tables take.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "saguaro_qfn/core/compiled_geo.hpp"   // strata::geo::kQwen4 (Turing's Q6_K head table is Qwen4-35B-A3B's)
#include "saguaro_qfn/core/sm75_series.hpp"    // strata::sm75_switch (sm75_il_on follows SAGUARO_SM75_PERF)

namespace strata::kernels::il_table {

// Rows a warp at 2-4 columns ([ncols - 2]) by the matrix's row count, in classes: below 2048 (the keys' 512), 4096 (the
// output projections' 2560), 8192 (the gate projection's 6144), 12288 (qkv's 10240), and more (the queries' 12288, the
// head's 248K); 0: native_mmvq's kernels. The fork tuned its table on an RTX 3090. This one is read off
// mmvq_il_parity --bench on an RTX 3060 (sm_86) and an RTX 5070 (sm_120) together: per cell the rows count (1/2/4) whose
// worse card still takes at least 3% off native_mmvq's time, else 0; classes without a measured shape take their
// neighbour's value. Every choice is bitwise the same output, so the table is only speed.
struct IlRows { int type; uint8_t r[3][5]; };
constexpr IlRows kIlRowsShared[] = {   // sm_86 + sm_120, and the fallback for every other sm_80+ card
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
};
// Per-architecture tables (P10).  A card whose compute capability (major * 10 + minor) is listed here uses its own table;
// every other sm_80+ card uses kIlRowsShared.  sm_89 (Ada) has none yet: nobody measured it (we have no such card), so
// it takes the shared table, which sits between the measured sm_86 and sm_120.  To add one, run
// `mmvq_il_parity --bench --emit-table` on the card (docs/MMVQ_IL_TABLE.md), paste the printed block as a
// `constexpr IlRows kIlRows_89[]` and add {89, kIlRows_89, sizeof(kIlRows_89) / sizeof(IlRows)} below.  Each choice
// is bitwise the same output, so a table is only speed.  Without a rebuild: SAGUARO_MMVQ_IL_ROWS (see il_env_rows).
// Volta (sm_70): read off mmvq_il_parity --bench on a V100-SXM2-32GB (two runs, mean), the same rule - per cell the
// rows count whose every measured shape takes at least 3% off native_mmvq's time (e.g. the Q5_K head at 3 columns
// 1094 -> 821 us, Q6_K 12288 rows 68.9 -> 47.9 us), else 0; unmeasured classes take a neighbour's value (PR 1401)
constexpr IlRows kIlRows_70[] = {
    {23, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 2, 4, 4}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 1, 1, 1, 1}, {0, 2, 2, 2, 2}, {0, 2, 2, 4, 2}}},   // Q6_K
};
// Pascal (sm_60), read off mmvq_il_parity --bench --emit-table on a Tesla P100-PCIE-16GB (three runs, identical
// tables), the same 3% rule.  Pascal has no dp4a (strata_dp4a: four vmad), so the kernels are compute-bound and more rows a
// warp (weights and activations reused across rows) win 15-35% on the large shapes.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_60[] = {
    {23, {{0, 4, 4, 4, 4}, {2, 4, 2, 4, 4}, {1, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 0, 0, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {0, 4, 2, 2, 4}, {0, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 4}, {0, 0, 0, 4, 4}, {0, 0, 0, 4, 4}}},   // Q6_K
};
// Pascal with dp4a (sm_61), read off mmvq_il_parity --bench --emit-table on a Tesla P40 (three runs: a cell is non-zero
// only where every run picked a rows count that takes at least 3% off native_mmvq's time; where the runs disagreed on
// the count, the one that won twice).  E.g. IQ4_XS 2560x10240 at 2 columns 112 -> 65 us, Q6_K 12288x2560 at 4
// columns 189 -> 127 us, the Q5_K head at 3 columns 2545 -> 1766 us.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_61[] = {
    {23, {{2, 4, 4, 4, 4}, {4, 4, 4, 4, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q4_K
    {13, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 4, 4, 4, 4}, {2, 4, 2, 2, 2}}},   // Q6_K
    {11, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K
    // Q8_0 (SAGUARO_SM61_Q8IL, the batched decode rows): 2 rows a warp wherever n_out >= 2048 (the measured 61
    // cells' home), small matrices keep native_mmvq's kernels.  Not card-measured yet - every cell is bitwise
    // native_mmvq (q8il_rows_test here, mmvq_il_parity's Q8_0 cases on the card), so this row is speed alone:
    // retune it with mmvq_il_parity --bench --emit-table on the P40.  1.3.6 ships Q8_0 IL off on sm_61 (the
    // p40-nonfinite-136 blocker), so these rows apply only under SAGUARO_SM61_Q8IL=1; no other card has Q8_0 rows.
    {8,  {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q8_0
};
// RTX 30-series (sm_86), 143-dense: read off mmvq_il_parity --bench --emit-table on an RTX A4000 with the engine's real
// shapes (the output projections have 6144 inputs, not 4096), per cell the rows count whose worst measured shape is under
// 0.97 of native_mmvq's time. The four older rows are the shared table's; Q3_K (the Q2_0 pack's main dense type) is new.
constexpr IlRows kIlRows_86[] = {
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {1, 1, 1, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K (two runs; 2560x10240 at 4 columns 120 -> 70 us)
};
// RTX PRO 5000 Blackwell (sm_120), 147-verify: read off mmvq_il_parity --bench --emit-table with the engine's shapes, the
// same 3% rule; it takes the interleaved kernels in more cells than the shared table (e.g. the Q5_K head at 2 columns
// 507 -> 367 us, IQ4_XS 2560x10240 at 3 columns 20.7 -> 14.9 us).  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_120[] = {
    {23, {{0, 1, 2, 2, 2}, {0, 4, 4, 4, 4}, {0, 2, 2, 4, 2}}},   // IQ4_XS
    {12, {{0, 0, 2, 1, 1}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 1, 1}, {0, 1, 4, 2, 4}, {0, 1, 2, 1, 2}}},   // Q5_K
    {14, {{0, 0, 2, 1, 1}, {0, 0, 4, 2, 4}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q3_K
};
// Turing (sm_75): read off mmvq_il_parity --bench --emit-table on an RTX 2080 Ti 22 GB (SM 1650 MHz), the same 3% rule.
// The plain multi-column kernels are bound by dp4a throughput on Turing from 2 columns on (IQ4_XS 2560x10240 at 4
// columns 81.1 -> 37.4 us, the Q5_K head 1671 -> 1045 us); bitwise equal to native_mmvq.  No one-column table here:
// the engine's dedicated single-column kernels (native_q3_k_mmvq) sum in another order, and the gain was 0.5%.
constexpr IlRows kIlRows_75[] = {
    {23, {{2, 2, 2, 2, 2}, {2, 2, 4, 2, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 4, 2, 4, 4}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 4, 2, 2, 4}, {1, 4, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 1, 2, 1}, {0, 2, 2, 4, 4}, {0, 4, 4, 4, 4}}},   // Q6_K
    {11, {{1, 2, 4, 4, 4}, {1, 2, 4, 4, 4}, {1, 2, 2, 2, 2}}},   // Q3_K
};
// Qwen4-35B-A3B's Turing table: its head (248320 x 2048, the n_out >= 12288 class) on a T4: 2 columns 3.01 -> 2.71 ms at
// 2 rows a warp, 4 columns 3.26 -> 3.12 ms (opus-pathb-perf micro/il_bench; every rows count is bitwise the same)
constexpr IlRows kIlRows_75_qwen4[] = {
    {23, {{2, 2, 2, 2, 2}, {2, 2, 4, 2, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 4, 2, 4, 4}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 4, 2, 2, 4}, {1, 4, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 1, 2, 2}, {0, 2, 2, 4, 4}, {0, 4, 4, 4, 2}}},   // Q6_K
    {11, {{1, 2, 4, 4, 4}, {1, 2, 4, 4, 4}, {1, 2, 2, 2, 2}}},   // Q3_K
};
static_assert(sizeof(kIlRows_75_qwen4) == sizeof(kIlRows_75), "the two Turing tables: the same types");
// 147-verify: 5-8 columns (a verify window of 5+ rows) by n_out class, per architecture; 0 = native_mmvq's kernels.  Every
// choice is bitwise native_mmvq's output (mmvq_il_parity, T 1-8), so a table is only speed.  Measured on an RTX PRO 5000
// Blackwell (sm_120) with mmvq_il_parity --bench --emit-table; other cards have no table yet and keep native_mmvq's
// kernels at 5+ columns.  SAGUARO_MMVQ_IL_WIDE=0 turns the 5-8 column path off.
struct IlRows58 { int type; uint8_t r[4][5]; };
constexpr IlRows58 kIlRows58_120[] = {   // 4 = 2 rows a warp here (launch_il_rows)
    {23, {{0, 4, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 4, 2, 4, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 4, 4, 4}, {0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 4, 2, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 2, 4, 2, 2}}},   // Q5_K
    {14, {{0, 2, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 4, 4, 4, 2}}},   // Q6_K
    {11, {{0, 2, 4, 2, 4}, {0, 2, 2, 4, 4}, {0, 2, 2, 2, 4}, {0, 4, 2, 2, 2}}},   // Q3_K
};
// Pascal (sm_61) for 5..8 columns (the verify window past four rows), Q8_0 only, SAGUARO_SM61_Q8IL: the same
// 2-rows-a-warp default as its 2..4-column cells, small matrices 0.  A design default off-card, speed only
// (bitwise native_mmvq, mmvq_il_parity's Q8_0 cases T 5-8); 1.3.6 ships Q8_0 IL off on sm_61, so these rows apply
// only under SAGUARO_SM61_Q8IL=1, and SAGUARO_MMVQ_IL_WIDE=0 turns the whole 5..8-column path off.  No other card has
// 5..8-column Q8_0 rows.
constexpr IlRows58 kIlRows58_61[] = {
    {8, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q8_0 (4 = 2 rows a warp)
};
struct Il58Arch { int cc; const IlRows58* t; size_t n; };
constexpr Il58Arch kIl58Arch[] = {
    {120, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},
    {1201, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},   // a 12.0 card with 80+ SMs (il_cc)
    {61, kIlRows58_61, sizeof(kIlRows58_61) / sizeof(IlRows58)},   // the P40's batched Q8_0 rows (SAGUARO_SM61_Q8IL)
};
// One column: rows a warp by n_out class, 0 = native_mmvq's single-column kernels (SAGUARO_MMVQ_IL_T1=0 turns this off).
struct Il1Rows { int type; uint8_t r[5]; };
constexpr Il1Rows kIl1Rows_86[] = {
    {11, {0, 1, 1, 1, 1}},   // Q3_K: 2560x10240 60 -> 43 us, 6144x2560 30 -> 26 us on the A4000
};
// Tesla P40 (sm_61), the same three runs: IQ4_XS 2560x10240 102 -> 58 us, the Q5_K head 1754 -> 1507 us
constexpr Il1Rows kIl1Rows_61[] = {
    {23, {2, 2, 4, 4, 4}},   // IQ4_XS
    {13, {0, 0, 0, 2, 2}},   // Q5_K
    {11, {0, 0, 2, 2, 2}},   // Q3_K
};
// T4, Qwen4-35B-A3B's Q6_K head (248320 x 2048; Qwen4 only): 3.12 -> 2.50 ms at 4 rows a warp (2: 2.54, 1: 2.84;
// micro/il_bench, bitwise the same)
constexpr Il1Rows kIl1Rows_75[] = {
    {14, {0, 0, 0, 0, 4}},   // Q6_K
};
struct Il1Arch { int cc; const Il1Rows* t; size_t n; };
constexpr Il1Arch kIl1Arch[] = {
    {61, kIl1Rows_61, sizeof(kIl1Rows_61) / sizeof(Il1Rows)},
    {86, kIl1Rows_86, sizeof(kIl1Rows_86) / sizeof(Il1Rows)},
    {75, kIl1Rows_75, sizeof(kIl1Rows_75) / sizeof(Il1Rows)},   // (Qwen4-35B-A3B only: il_rows)
};
inline bool il_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] != '0';
}
inline bool il_t1_on() { static const bool on = il_env_on("SAGUARO_MMVQ_IL_T1"); return on; }
inline bool il_q3k_on() { static const bool on = il_env_on("SAGUARO_MMVQ_IL_Q3K"); return on; }
// Pascal (sm_61, the P40): Q8_0 joins the interleaved multi-row family for the verify window's batched rows (the
// decoding chats + MTP draft rows): one weight-block load, one dp4a chain per column, bitwise the per-row kernel
// (q8il_rows_test off-card, mmvq_il_parity's Q8_0 cases on the card).
//
// 1.3.6 rc1 blocker (p40-nonfinite-136): ON by default on sm_61 this kernel made the P40's logits non-finite at every
// position - a prompt window at 0, a decode window at 29, every request - while 1.3.5, with no Q8_0 IL path, is fine.
// The manager's bisect isolated it: SAGUARO_SM61_Q8IL=0 makes the greedy output bitwise 1.3.5's.  The arithmetic is
// the per-row kernel's own (q8il.hpp's q8il_dot is small_q8_dot's expression, and q8il_rows_test pins the batched
// walk and a byte-wise scalar reference bit for bit), and a bounded int32 dot plus two fp16 block scales cannot yield
// a non-finite, so the cause is this card's execution of the batched kernel, not the math.  Paul's box is the only
// sm_61 build path and it builds with CUDA 12.0 (CUDA 13 dropped sm_61), so a codegen fix can be neither reproduced
// nor verified on this cardless box.  Q8_0 IL therefore ships default OFF on sm_61 for 1.3.6: unset or =0 keeps Q8_0
// on native_mmvq's per-row kernels (bitwise 1.3.5), =1 opts the kernel back in (the SAGUARO_SM61_Q8ROWS1 idiom) for
// the manager's on-card investigation and retune.  Only 6.1 has a Q8_0 table, so no other card takes the kernel
// unless a test names rows for type 8 with SAGUARO_MMVQ_IL_ROWS / native_mmvq_il_tune.
inline bool sm61_q8il_on() {
    static const bool on = [] { const char* v = std::getenv("SAGUARO_SM61_Q8IL"); return v != nullptr && v[0] == '1'; }();
    return on;
}
struct IlArch { int cc; const IlRows* t; size_t n; };
constexpr IlArch kIlArch[] = {
    {60, kIlRows_60, sizeof(kIlRows_60) / sizeof(IlRows)},   // Pascal GP100: measured on a Tesla P100
    {61, kIlRows_61, sizeof(kIlRows_61) / sizeof(IlRows)},   // Pascal with dp4a: measured on a Tesla P40
    {75, kIlRows_75, sizeof(kIlRows_75) / sizeof(IlRows)},   // Turing: measured on an RTX 2080 Ti
    {70, kIlRows_70, sizeof(kIlRows_70) / sizeof(IlRows)},   // Volta: PR 1401, measured on a V100-SXM2
    {86, kIlRows_86, sizeof(kIlRows_86) / sizeof(IlRows)},   // 143-dense: RTX A4000 with the real shapes (Q3_K added)
    // 147-verify: RTX PRO 5000 Blackwell (110 SMs).  Only 12.0 cards with 80+ SMs (il_cc's 1201) take it: the shared table
    // was measured on an RTX 5070 (48 SMs) and stays that card's
    {1201, kIlRows_120, sizeof(kIlRows_120) / sizeof(IlRows)},
};
// SAGUARO_MMVQ_IL_ROWS="type:ncols:r0,r1,r2,r3,r4;..." overrides single rows of the table for every card (type = ggml
// type 23/12/13/14, ncols 2-4, r* = rows a warp 0/1/2/4 for the five n_out classes).  Parsed once.
struct IlEnvRow { int type, ncols; uint8_t r[5]; };
inline const std::vector<IlEnvRow>& il_env_rows() {
    static const std::vector<IlEnvRow> v = [] {
        std::vector<IlEnvRow> out;
        const char* e = std::getenv("SAGUARO_MMVQ_IL_ROWS");
        if (!e) return out;
        std::string str(e);
        size_t pos = 0;
        while (pos < str.size()) {
            size_t end = str.find(';', pos);
            if (end == std::string::npos) end = str.size();
            int t = 0, n = 0, r[5] = {0, 0, 0, 0, 0}, used = 0;
            if (std::sscanf(str.substr(pos, end - pos).c_str(), "%d:%d:%d,%d,%d,%d,%d%n", &t, &n, &r[0], &r[1], &r[2], &r[3],
                            &r[4], &used) >= 7 && n >= 1 && n <= 4) {
                IlEnvRow x{t, n, {}};
                bool ok = true;
                for (int i = 0; i < 5; ++i) { ok = ok && (r[i] == 0 || r[i] == 1 || r[i] == 2 || r[i] == 4); x.r[i] = (uint8_t) r[i]; }
                if (ok) out.push_back(x);
                else std::fprintf(stderr, "saguaro: SAGUARO_MMVQ_IL_ROWS: rows must be 0/1/2/4 - entry ignored\n");
            } else {
                std::fprintf(stderr, "saguaro: SAGUARO_MMVQ_IL_ROWS: cannot read '%s' (type:ncols:r0,r1,r2,r3,r4) - ignored\n",
                             str.substr(pos, end - pos).c_str());
            }
            pos = end + 1;
        }
        return out;
    }();
    return v;
}
// The rows a warp for a card of compute capability `cc` (major * 10 + minor); 0: native_mmvq's kernels.  Pure, so a test
// can check every architecture's table without that card.
inline int rows_for(int cc, int type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols > 4) {   // 147-verify: 5..8 columns, only where a card measured its table
        static const bool wide = il_env_on("SAGUARO_MMVQ_IL_WIDE");
        if (!wide) return 0;
        if (type == 11 && !il_q3k_on()) return 0;
        if (type == 8 && !sm61_q8il_on()) return 0;   // SAGUARO_SM61_Q8IL off (1.3.6 default; =1 opts in): Q8_0 keeps native_mmvq's kernels
        for (const Il58Arch& a : kIl58Arch)
            if (a.cc == cc)
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[ncols - 5][cls];
        return 0;
    }
    for (const IlEnvRow& e : il_env_rows())
        if (e.type == type && e.ncols == ncols) return e.r[cls];
    if (ncols == 1) {   // 143-dense: one column (the plain q8_1 blocks, no interleaved copy); SAGUARO_MMVQ_IL_T1=0 turns it off
        if (!il_t1_on()) return 0;
        for (const Il1Arch& a : kIl1Arch)
            if (a.cc == cc && (cc != 75 || strata::geo::kQwen4))
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[cls];
        return 0;
    }
    if (type == 11 && !il_q3k_on()) return 0;   // SAGUARO_MMVQ_IL_Q3K=0: Q3_K keeps native_mmvq's kernels
    if (type == 8 && !sm61_q8il_on()) return 0;   // SAGUARO_SM61_Q8IL off (1.3.6 default; =1 opts in): Q8_0 keeps native_mmvq's kernels
    const IlRows* t = kIlRowsShared;
    size_t n = sizeof(kIlRowsShared) / sizeof(IlRows);
    static const bool own120 = il_env_on("SAGUARO_MMVQ_IL_120");   // 147-verify: =0 gives a big 12.0 card the shared table again
    for (const IlArch& a : kIlArch)
        if (a.cc == cc && a.t != nullptr && (cc != 1201 || own120)) { t = a.t; n = a.n; }
    if (t == kIlRows_75 && strata::geo::kQwen4) t = kIlRows_75_qwen4;
    for (size_t i = 0; i < n; ++i)
        if (t[i].type == type) return t[i].r[ncols - 2][cls];
    return 0;
}

// sm_80 and newer (measured on sm_86 and sm_120), Volta (sm_70) and Pascal (sm_60, sm_61), each with its own table
// above; Turing takes kIlRows_75 by default since K1 (SAGUARO_SM75_PERF=0 puts it back on native_mmvq's kernels)
// Volta (PR 1401): ON by default on a V100-class card since K1 (the interleaved kernels are "bitwise equal to
// native_mmvq's, mmvq_il_parity"; PR 1401's author measured them on a V100-SXM2) - SAGUARO_SM70_TABLE=0 keeps
// native_mmvq's kernels there, =1 forces the table (unchanged); the card confirmation rides the manager's V100 list.
inline bool sm70_opt_in() { const char* v = std::getenv("SAGUARO_SM70_TABLE"); return v == nullptr || std::atoi(v) != 0; }
// Pascal (sm_60, GP100): the same interleaved kernels (bitwise equal to native_mmvq's, mmvq_il_parity), its own table
// kIlRows_60.  SAGUARO_SM60_TABLE=0 keeps native_mmvq's kernels on a P100; any other value (or unset) uses the table.
// SAGUARO_SM75_IL=0 / 1 forces the table off / on; unset it follows SAGUARO_SM75_PERF, on by default (Turing only)
inline bool sm75_il_on(int major, int minor) { return strata::sm75_switch("SAGUARO_SM75_IL", major, minor); }
inline bool sm60_table_on() { const char* v = std::getenv("SAGUARO_SM60_TABLE"); return v == nullptr || std::atoi(v) != 0; }
// Pascal (sm_61: Tesla P40 / P4, GTX 10 series; native dp4a): the same interleaved kernels (bitwise equal to
// native_mmvq's, mmvq_il_parity), its own table kIlRows_61.  SAGUARO_SM61_TABLE=0 keeps native_mmvq's kernels.
inline bool sm61_table_on() { const char* v = std::getenv("SAGUARO_SM61_TABLE"); return v == nullptr || std::atoi(v) != 0; }

// Whether a card of compute capability (major, minor) takes the interleaved kernels at all: sm_80 and newer always,
// Volta (sm_70), Turing (sm_75) and Pascal (sm_60, sm_61) per their switches above.  The condition native_mmvq.cu's
// il_arch_ok() used to inline, so the test can pin it without a card.
inline bool arch_allowed(int major, int minor) {
    return major >= 8 || (major == 7 && minor == 0 && sm70_opt_in()) || (major == 7 && minor == 5 && sm75_il_on(major, minor)) ||
           (major == 6 && minor == 0 && sm60_table_on()) || (major == 6 && minor == 1 && sm61_table_on());
}

}  // namespace strata::kernels::il_table
