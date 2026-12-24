// models/nemochonk/kernels/mm_il_table.hpp - the per-card rows-a-warp tables for the family's decode GEMVs
// (the Q8_0 dense GEMVs of kernels/mm.cu - mm and mm_q8_multi - and the grouped experts' GEMVs of
// moe/moe_gpu.cu - gemv_kernel / gemv_mx_rows_kernel), their lookup, and the one switch that forces the old
// kernels.  PLAN-nc-speed-mmvq (R3 of ref/UPSTREAM-nemochonk.md): QFN IS THE REFERENCE, so this is a port of
// QFN's interleaved-decode table header (engines/qfn/include/saguaro_qfn/kernels/mmvq_il_table.hpp, documented in
// docs/MMVQ_IL_TABLE.md) with the family's own kernels behind it: the same call shape - a pure header (no
// CUDA) holding the tables, the lookup (rows_for), the per-card keys and the env overrides, while the launch
// side asks it (QFN: native_mmvq.cu's native_mmvq_il_rows_for / il_cc / native_mmvq_il,
// engines/qfn/src/kernels/cuda/native_mmvq.cu:3447-3567) and declines to the old kernels when the table says
// 0 (QFN's native_mmvq_il_supported's shape, native_mmvq.cu:3523-3528).
//
// Every cell is bitwise the same output as the old fixed-geometry dispatch: the geometry changes how many
// rows share a warp and nothing else - each output row's dot is the same products in the same order (the
// dense GEMV's rows share one activation quantization and one lane-to-block map whatever R is, and the
// experts' rows kernel is documented bit-identical to the per-row one, moe_gpu.cu:1036-1039) - so a table is
// only speed, the rule of docs/MMVQ_IL_TABLE.md:6-8.  The cells that ship here are the T4's measured shapes
// pinned (c85644154: the experts' GEMV up 76 -> 131, down 91 -> 148 GB/s; the dense GEMVs' 1 / 4 / 8 rows a
// warp are the old dispatch's own choice per row count) as every card's default; the P40's and the 9070 XT's
// tables are design defaults off-card until the manager's on-card sweep reads them (QFN's kIlRows_61 Q8_0 row
// ships the same way, mmvq_il_table.hpp:74-79 - "Not card-measured yet ... this row is speed alone").
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace nemochonk::kernels::il_table {

// The ggml type ids the tables key on (moe/moe_types.hpp's enums; ggml-common.h's): Q8_0 = 8 (the dense
// projections, the head, the MoE layer's dense rows and the Q8_0 experts), MXFP4 = 39 (the experts).
constexpr int kTypeQ8_0 = 8, kTypeMXFP4 = 39;

// One card's table: rows a warp by (rows class, n_out class), per type; 0 = the old fixed dispatch.
//
// Rows class - the GEMV family's 8-row cap (mm.cu's kGvRows, moe_gpu.cu's kGvRows): 0 = 1 row (the decode
// step, one chat), 1 = 2-4 rows (a small batch / a verify window), 2 = 5-8 rows.  The experts' GEMVs run one
// activation row per item, so their cells live in class 0.
// N_out classes - QFN's five (mmvq_il_table.hpp:241): below 2048 (the k / v projections' 256, the router's
// 512, the experts' down and the latent's 768), 4096 (the 3072 outputs), 8192 (the 4096 outputs - the
// experts' up), 12288 (the dense FFN's 12288), and more (the head's 262144).
//
// Q8_0 (type 8): the activation rows a warp - the GEMV kernel's template R, one of 1 / 4 / 8 (mm.cu's
// kGvRows family).  A cell must cover the call's rows (the kernel drops rows past R, mm.cu:237): gemv_rows
// holds that guard, a cell that does not falls back to the old dispatch.
// MXFP4 (type 39): the output rows a warp - gemv_mx_rows_kernel's RPW, 2 or 4 (moe_gpu.cu:1041-1105);
// 1 = the per-row kernel (gemv_kernel, R = 1); 0 = the old stage dispatch (launch_stage's in-keyed rule,
// moe_gpu.cu:1106-1119).  The old rule keys on the input width; the table keys on n_out like QFN's - the two
// agree on every published shape (the up: 768 in / 4096 out takes 4, the down: 4096 in / 768 out takes 2),
// and a shape where they would differ is speed only, the products being the same either way.
struct GvRows { int type; uint8_t r[3][5]; };

// Tesla T4 (sm_75): the shapes the decode GEMVs were measured and tuned on (c85644154's up 131 / down 148
// GB/s; the dense 1 / 4 / 8 rows a warp are the old dispatch's own per-row-count choice, 11a816e43) - pinned
// here as every card's default until its own table is read off the card.
constexpr GvRows kGvRows_75[] = {
    {8,  {{1, 1, 1, 1, 1}, {4, 4, 4, 4, 4}, {8, 8, 8, 8, 8}}},   // Q8_0: 1 / 4 / 8 rows a warp by the row count
    {39, {{2, 0, 4, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}},   // MXFP4: the down's 768 outputs 2 rows, the up's 4096 4
};
// Tesla P40 (sm_61): a design default off-card - not measured on this card yet (the family's P40 list; the
// manager's sweep reads it).  The cells are the T4's until then: every cell is bitwise the old dispatch's
// output whatever it says, so a wrong cell costs time, never tokens (docs/MMVQ_IL_TABLE.md:6-8); retune it
// the way QFN retunes kIlRows_61 (docs/MMVQ_IL_TABLE.md:54-59).
constexpr GvRows kGvRows_61[] = {
    {8,  {{1, 1, 1, 1, 1}, {4, 4, 4, 4, 4}, {8, 8, 8, 8, 8}}},   // Q8_0 (design default)
    {39, {{2, 0, 4, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}},   // MXFP4 (design default)
};
// RX 9070 XT (gfx1201): a design default off-card, the same as the P40's - the 9070 XT's 644 GB/s moves the
// balance (ref/UPSTREAM-nemochonk.md:255-256), so its table is the first the manager's sweep should read.
constexpr GvRows kGvRows_1201[] = {
    {8,  {{1, 1, 1, 1, 1}, {4, 4, 4, 4, 4}, {8, 8, 8, 8, 8}}},   // Q8_0 (design default)
    {39, {{2, 0, 4, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}},   // MXFP4 (design default)
};

// The per-card keys (QFN's kIlArch, mmvq_il_table.hpp:196-205).  A card whose key is listed here uses its
// table; every other card - and the fake / a cardless query's 0 - takes the old fixed dispatch (QFN gives
// unmeasured sm_80+ cards its shared table; the family has none yet, and the old dispatch is the safe side).
struct GvArch { int cc; const GvRows* t; size_t n; };
constexpr GvArch kGvArch[] = {
    {75, kGvRows_75, sizeof(kGvRows_75) / sizeof(GvRows)},       // Tesla T4 (sm_75)
    {61, kGvRows_61, sizeof(kGvRows_61) / sizeof(GvRows)},       // Tesla P40 (sm_61)
    {1201, kGvRows_1201, sizeof(kGvRows_1201) / sizeof(GvRows)}, // RX 9070 XT (gfx1201)
};

// The n_out class (QFN's five, mmvq_il_table.hpp:241): below 2048 / 4096 / 8192 / 12288 / more.
inline constexpr int n_out_class(int n_out) {
    return n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
}
// The rows class: 0 = 1 row, 1 = 2-4, 2 = 5-8 (the GEMV family's cap); -1 past it (the caller's tiled
// kernel takes those rows, mm.cu:432-437 / moe_gpu.cu's tile path - no table reads them).
inline constexpr int rows_class(int rows) {
    return rows < 1 ? -1 : rows == 1 ? 0 : rows <= 4 ? 1 : rows <= 8 ? 2 : -1;
}

// SAGUARO_MMVQ_IL_ROWS's analogue (mmvq_il_table.hpp:206-236): NEMOCHONK_MMVQ_IL_ROWS="type:rc:r0,r1,r2,r3,r4;..."
// overrides one row (rc = the rows class 0-2) of every card's table - the manager's off-card retuning and the
// tests' lever, the same no-rebuild override QFN ships.  Parsed once.
struct EnvRow { int type, rc; uint8_t r[5]; };
inline const std::vector<EnvRow>& env_rows() {
    static const std::vector<EnvRow> v = [] {
        std::vector<EnvRow> out;
        const char* e = std::getenv("NEMOCHONK_MMVQ_IL_ROWS");
        if (!e) return out;
        std::string str(e);
        size_t pos = 0;
        while (pos < str.size()) {
            size_t end = str.find(';', pos);
            if (end == std::string::npos) end = str.size();
            int t = 0, rc = 0, r[5] = {0, 0, 0, 0, 0}, used = 0;
            if (std::sscanf(str.substr(pos, end - pos).c_str(), "%d:%d:%d,%d,%d,%d,%d%n", &t, &rc, &r[0], &r[1], &r[2],
                            &r[3], &r[4], &used) >= 7 &&
                rc >= 0 && rc <= 2) {
                EnvRow x{t, rc, {}};
                bool ok = true;
                for (int i = 0; i < 5; ++i) {
                    ok = ok && (r[i] == 0 || r[i] == 1 || r[i] == 2 || r[i] == 4 || r[i] == 8);
                    x.r[i] = (uint8_t) r[i];
                }
                if (ok) out.push_back(x);
                else std::fprintf(stderr, "saguaro: NEMOCHONK_MMVQ_IL_ROWS: rows must be 0/1/2/4/8 - entry ignored\n");
            } else {
                std::fprintf(stderr, "saguaro: NEMOCHONK_MMVQ_IL_ROWS: cannot read '%s' (type:rc:r0,r1,r2,r3,r4) - ignored\n",
                             str.substr(pos, end - pos).c_str());
            }
            pos = end + 1;
        }
        return out;
    }();
    return v;
}

// The rows a warp for a card of key `arch` (QFN's rows_for's shape, mmvq_il_table.hpp:239-274, less its
// per-card path switches - the family's one switch rides in gemv_rows); 0: the old fixed dispatch.  Pure, so
// tests/mm_il_table_test.cpp pins every card's table without the card (arch_kernel_map_test's pattern).
inline int rows_for(int arch, int type, int rows, int n_out) {
    const int rc = rows_class(rows);
    if (rc < 0) return 0;
    const int cls = n_out_class(n_out);
    for (const EnvRow& e : env_rows())
        if (e.type == type && e.rc == rc) return e.r[cls];
    for (const GvArch& a : kGvArch)
        if (a.cc == arch)
            for (size_t i = 0; i < a.n; ++i)
                if (a.t[i].type == type) return a.t[i].r[rc][cls];
    return 0;
}

// The one switch (the plan's): unset keeps the old fixed-geometry kernels everywhere - the rc1 path and the
// switch's off arm (the tables, the env rows and the tune hook all decline; QFN's per-card switches' shape,
// mmvq_il_table.hpp:281-297; the family's own NEMOCHONK_GV_STAGE / NEMOCHONK_MMQ idiom, moe_gpu.cu:1106-1112,
// nc_ops_gpu.cu:146-152).  rc2 ships the table path off until the card window measures it: =1 takes it
// (=0 also declines).  Read once per process.
inline bool il_on() {
    static const bool on = [] {
        const char* v = std::getenv("NEMOCHONK_MMVQ_IL");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// Tests and benchmarks (QFN's native_mmvq_il_tune, native_mmvq.cu:3470-3472): force rows a warp for one
// type - every GEMV of that type takes it (0: the table).  The device parity test drives every geometry
// through it in one process; the launchers ask it before the table.
inline int& tune_slot(int type) {
    static int t[64] = {};
    return t[((unsigned) type) & 63u];
}
inline void il_tune(int type, int rows) {
    if (type >= 0 && type < 64) tune_slot(type) = rows;
}
inline int il_tuned(int type) { return (type >= 0 && type < 64) ? tune_slot(type) : 0; }

// The rows a warp a kernel instantiation exists for, by type: the dense Q8_0 GEMV instantiates 1 / 4 / 8
// (mm.cu's kGvRows family); the experts' rows kernel instantiates 2 / 4 and 1 is the per-row kernel
// (moe_gpu.cu's launch_stage / launch_gemv_r).  0 (the old dispatch) is always valid; a Q8_0 cell must
// cover the call's rows (r >= rows: the kernel drops rows past R, mm.cu:237).
inline bool rows_valid(int type, int r, int rows) {
    if (r == 0) return true;
    if (type == kTypeQ8_0) return (r == 1 || r == 4 || r == 8) && r >= rows;
    if (type == kTypeMXFP4) return r == 1 || r == 2 || r == 4;
    return false;
}

// The dispatcher's one rule, pure - the .cu launchers (kernels/mm.cu's mm / mm_q8_multi, moe/moe_gpu.cu's
// launch_gemv) and the off-card test both run it.  The rows a warp the GEMV takes for `rows` activation rows
// over `n_out` outputs on a card of key `arch`; 0: the old fixed dispatch (the caller's own choice - QFN's
// native_mmvq_il's decline-to-native_mmvq shape, native_mmvq.cu:3530-3535).  The tune hook wins (tests /
// benchmarks), else the card's table when the one switch is on; a cell that is not valid for the type or -
// for Q8_0 - that does not cover the rows falls back to the old dispatch.
inline int gemv_rows(int arch, int type, int rows, int n_out) {
    if (!il_on()) return 0;
    if (rows_class(rows) < 0) return 0;
    int r = il_tuned(type);
    if (r == 0) r = rows_for(arch, type, rows, n_out);
    return rows_valid(type, r, rows) ? r : 0;
}

}  // namespace nemochonk::kernels::il_table