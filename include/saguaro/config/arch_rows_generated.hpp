// include/saguaro/config/arch_rows_generated.hpp - the per-arch default rows (1.4 P6 item 6,
// started early: PLAN-p6-arch-rows; ARCH 4, 4.1; SPEC CFG-4, CFG-5; D-005).
//
// GENERATED - do not edit by hand:  python3 tools/gen_tuning_table.py   (writes this file; --check
// verifies it).  The source data is runtime/tuning/<family>.toml - one row per exact target, the
// measurement evidence as the TOML's comments.  The rows are today's hand-written tables
// (engines/qfn/src/core/nv_defaults.cpp, arch_defaults.cpp, src/ds4/ds4_arch_defaults.cpp)
// moved value for value; the lookups read these arrays instead of their hand-written switches,
// and tools/tuning/arch_rows_equiv.py proves every (arch, key) pair resolves the same before
// and after.
//
// A row matches its target exactly - today's exact-cc / exact-gfx matching (the compute
// capability as "sm_<major><minor>", the gcnArchName with the feature suffix out); the class
// tree that replaces it is P6 item 2.  The off switch is read by the lookup - the literal getenv
// stays in the lookup's source so the name reaches serve/env_switches.py (the scan in
// tools/gen_env_switch_table.py sees a literal getenv only).
#pragma once

#include <cstddef>

namespace saguaro::config {

// A row's (key, value) pair, in the row's order: the key is the switch's SAGUARO_* name, the
// engine reads it by that name; the user's setting always wins (apply skips a key already set,
// whatever it is).
struct ArchRowValue { const char* key; const char* value; };

// One row of a family's per-arch defaults: the exact target the row matches, the row's off switch
// (=0 turns the row off), and the row's ordered values.  count 0 = the row is a key with an empty
// table (values is then nullptr).  The admission rule of the table the row replaces: a member
// joins only when it is measured exact AND faster on that architecture.
struct ArchDefaultRow {
  const char* target;
  const char* off_switch;
  const ArchRowValue* values;
  std::size_t count;
};

// ---- ds4: the cuda rows (runtime/tuning/ds4.toml;
//      src/ds4/ds4_arch_defaults.cpp reads them) ----

constexpr ArchDefaultRow kDs4CudaRows[] = {
    {"sm_61", "SAGUARO_DS4_SM61_DEFAULTS", nullptr, 0},
    {"sm_75", "SAGUARO_DS4_SM75_DEFAULTS", nullptr, 0},
};

// ---- ds4: the hip rows (runtime/tuning/ds4.toml;
//      src/ds4/ds4_arch_defaults.cpp reads them) ----

constexpr ArchDefaultRow kDs4HipRows[] = {
    {"gfx1200", "SAGUARO_DS4_GFX12_DEFAULTS", nullptr, 0},
    {"gfx1201", "SAGUARO_DS4_GFX12_DEFAULTS", nullptr, 0},
};

// ---- qfn: the nv rows (runtime/tuning/qfn.toml;
//      engines/qfn/src/core/nv_defaults.cpp reads them) ----

// The values pool: one block per row, in row order; the rows point into it.
constexpr ArchRowValue kQfnNvValues[] = {
    // sm_86 (nv.c80, SAGUARO_SM86_PERF): 148-nv, RTX 3060 + RTX A4000 (IQ3_XXS): the stack +9.6% / +14.6% (8/8), identity gate IDENTICAL
    {"SAGUARO_ADAPT_NOWAIT", "1"},
    {"SAGUARO_ADAPT_LAG", "2"},
    {"SAGUARO_CPU_IQ_ALL_EXACT1", "1"},
    {"SAGUARO_SIDE_MIXER", "2"},
    {"SAGUARO_ATTN_DAILY", "1"},
    {"SAGUARO_GR_UP75", "1"},
    {"SAGUARO_GU_SWIGLU", "1"},
    {"SAGUARO_QSA_ROWS", "1"},
    {"SAGUARO_B6_MMVQ_ROWS", "1"},
    // sm_75 (nv.c75, SAGUARO_SM75_STACK): K1: the live 4x T4 box's stack since 0.1.45, ON by default; every member exact
    {"SAGUARO_ADAPT_NOWAIT", "1"},
    {"SAGUARO_ADAPT_LAG", "2"},
    {"SAGUARO_SIDE_MIXER", "2"},
    {"SAGUARO_ATTN_DAILY", "1"},
    {"SAGUARO_QSA_ROWS", "1"},
    {"SAGUARO_KQ_SPLIT", "1"},
    {"SAGUARO_EXPERT_V2K", "1"},
    {"SAGUARO_SM75_Q8ROWS1", "1"},
    {"SAGUARO_MMQ_DIRECT", "1"},
    // sm_60 (nv.c60, SAGUARO_SM60_PERF): 148-nv, Tesla P100 (IQ3_XXS): the stack +17.8% (8/8), identity gate IDENTICAL
    {"SAGUARO_ADAPT_NOWAIT", "1"},
    {"SAGUARO_ADAPT_LAG", "2"},
    {"SAGUARO_SIDE_MIXER", "2"},
    {"SAGUARO_FUSE_WAIT", "2"},
    {"SAGUARO_B6_MMVQ_ROWS", "1"},
    {"SAGUARO_FUSE_DECODE", "1"},
    {"SAGUARO_GR_UP75", "1"},
    {"SAGUARO_PATTN_SM60", "1"},
    // sm_61 (nv.c61, SAGUARO_SM61_DEFAULTS): the P40 rows: PATTN_SM60 + DENSE_F32 measured (issues #4, #14), the expert family bitwise, SM61_EXPERT_GRP (issue #16)
    {"SAGUARO_PATTN_SM60", "1"},
    {"SAGUARO_DENSE_F32", "1"},
    {"SAGUARO_KQ_SPLIT", "1"},
    {"SAGUARO_EXPERT_V2K", "1"},
    {"SAGUARO_SM61_EXPERT_GRP", "1"},
    {"SAGUARO_TSUM", "1"},
    {"SAGUARO_SIDE_MIXER", "2"},
};

constexpr ArchDefaultRow kQfnNvRows[] = {
    {"sm_86", "SAGUARO_SM86_PERF", &kQfnNvValues[0], 9},
    {"sm_75", "SAGUARO_SM75_STACK", &kQfnNvValues[9], 9},
    {"sm_60", "SAGUARO_SM60_PERF", &kQfnNvValues[18], 8},
    {"sm_61", "SAGUARO_SM61_DEFAULTS", &kQfnNvValues[26], 7},
};

// ---- qfn: the arch rows (runtime/tuning/qfn.toml;
//      engines/qfn/src/core/arch_defaults.cpp reads them) ----

// The values pool: one block per row, in row order; the rows point into it.
constexpr ArchRowValue kQfnArchValues[] = {
    // gfx1200 (amd.rdna4, SAGUARO_GFX12_DEFAULTS): the gfx12 table (the PROMPT half of gfx1151's, exact on an R9700 - #1478, notes-142-amd.md) + 9165's Q8_PACKED
    {"SAGUARO_GDN_HEAD", "1"},
    {"SAGUARO_GDN_PP", "2"},
    {"SAGUARO_GDN_CONVL2", "1"},
    {"SAGUARO_GDN_NOY", "1"},
    {"SAGUARO_CVEC_FUSE", "1"},
    {"SAGUARO_Q8_PACKED", "1"},
    // gfx1201 (amd.rdna4, SAGUARO_GFX12_DEFAULTS): the gfx12 table (the PROMPT half of gfx1151's, exact on an R9700 - #1478, notes-142-amd.md) + 9165's Q8_PACKED
    {"SAGUARO_GDN_HEAD", "1"},
    {"SAGUARO_GDN_PP", "2"},
    {"SAGUARO_GDN_CONVL2", "1"},
    {"SAGUARO_GDN_NOY", "1"},
    {"SAGUARO_CVEC_FUSE", "1"},
    {"SAGUARO_Q8_PACKED", "1"},
    // gfx1151 (amd.rdna35, SAGUARO_GFX1151_DEFAULTS): the Strix Halo table: exact (bitwise) on Aurora, aurora_s23.md / experiments s23..s26
    {"SAGUARO_GDN_HEAD", "1"},
    {"SAGUARO_GDN_PP", "2"},
    {"SAGUARO_GDN_CONVL2", "1"},
    {"SAGUARO_GDN_NOY", "1"},
    {"SAGUARO_CVEC_FUSE", "1"},
    {"SAGUARO_HCD_EXACT", "1"},
    {"SAGUARO_PF_PAD", "1"},
    {"SAGUARO_TOPK_REG_MIN_BLOCKS", "4096"},
    {"SAGUARO_Q8_PACKED", "1"},
    {"SAGUARO_Q6_PACKED", "1"},
    {"SAGUARO_MMVF_ROWS", "1"},
    {"SAGUARO_ATTN_LANECELL", "1"},
    {"SAGUARO_EXPERT_V2", "1"},
    {"SAGUARO_TSUM", "1"},
    {"SAGUARO_LFUSE", "1"},
    {"SAGUARO_GDN_SPLIT", "1"},
    {"SAGUARO_QFUSE", "1"},
    {"SAGUARO_PLE_BATCH", "1"},
    {"SAGUARO_SH_STREAM", "1"},
};

constexpr ArchDefaultRow kQfnArchRows[] = {
    {"gfx1200", "SAGUARO_GFX12_DEFAULTS", &kQfnArchValues[0], 6},
    {"gfx1201", "SAGUARO_GFX12_DEFAULTS", &kQfnArchValues[6], 6},
    {"gfx1151", "SAGUARO_GFX1151_DEFAULTS", &kQfnArchValues[12], 19},
};

// ---- qfn: the igpu rows (runtime/tuning/qfn.toml;
//      engines/qfn/src/core/arch_defaults.cpp reads them) ----

// The values pool: one block per row, in row order; the rows point into it.
constexpr ArchRowValue kQfnIgpuValues[] = {
    // gfx1103 (amd.rdna3, SAGUARO_IGPU_DEFAULTS): the matrix-core prompt set of the integrated Radeons (153-igpu / 021-minipc); changes bits, KL-gated
    {"SAGUARO_HIP_WMMA", "1"},
    {"SAGUARO_PF_GEMM", "1"},
    {"SAGUARO_PA_FAST", "1"},
    {"SAGUARO_SELECT_WMMA", "1"},
    {"SAGUARO_HC_UPMIX", "1"},
    // gfx1150 (amd.rdna35, SAGUARO_IGPU_DEFAULTS): the matrix-core prompt set of the integrated Radeons (153-igpu / 021-minipc); changes bits, KL-gated
    {"SAGUARO_HIP_WMMA", "1"},
    {"SAGUARO_PF_GEMM", "1"},
    {"SAGUARO_PA_FAST", "1"},
    {"SAGUARO_SELECT_WMMA", "1"},
    {"SAGUARO_HC_UPMIX", "1"},
    // gfx1151 (amd.rdna35, SAGUARO_IGPU_DEFAULTS): the matrix-core prompt set of the integrated Radeons (153-igpu / 021-minipc); changes bits, KL-gated
    {"SAGUARO_HIP_WMMA", "1"},
    {"SAGUARO_PF_GEMM", "1"},
    {"SAGUARO_PA_FAST", "1"},
    {"SAGUARO_SELECT_WMMA", "1"},
    {"SAGUARO_HC_UPMIX", "1"},
};

constexpr ArchDefaultRow kQfnIgpuRows[] = {
    {"gfx1103", "SAGUARO_IGPU_DEFAULTS", &kQfnIgpuValues[0], 5},
    {"gfx1150", "SAGUARO_IGPU_DEFAULTS", &kQfnIgpuValues[5], 5},
    {"gfx1151", "SAGUARO_IGPU_DEFAULTS", &kQfnIgpuValues[10], 5},
};

}  // namespace saguaro::config
