// include/saguaro/config/tuning_table_generated.hpp - the compiled tuning table (ARCH 4, 4.1).
//
// GENERATED - do not edit by hand:  python3 tools/gen_tuning_table.py   (writes this file; --check
// verifies it).  The generator (tools/gen_tuning_table.py) holds the source data - the policy
// constants and the per-arch rows - and emits this header.
//
// Nothing reads it yet: the plan's own words, "No behaviour change: the engines don't read it
// yet".  P3 wires it (ref/PLAN-migration.md P3 items 1-3): claims with answer_reserve, the broker
// over the give-way table, evictables idle by recent_s.  tools/test_gen_tuning_table.py pins the
// give-way order (MEM-7: "The order is pinned by a test; changing it needs Ken" - D-002) and
// every constant here.
#pragma once

#include <cstdint>

namespace saguaro::config {

// ---- policy constants: compiled, not user settings (D-018: "Weights and aging live in the
// compiled tuning table, not a user setting") ----

// Ranks (D-004): 0-9, higher ranks get precedence and a larger share; rank 0 = idle time only.
constexpr int kRankCount = 10;
constexpr int kDefaultRank = 5;   // D-018; D-035: behind llama-swap without auth

// Aging (SCHED-5, D-018/r2-Q1): the effective rank - admission order only (D-032/rv-Q3) - is
// min(kRankCap, base + kAgeCap, base + floor(wait / kAgeStepS)); rank 0 never ages.  Once admitted
// a request is at its BASE rank for displacement, shares and expert-cache weighting (D-032/rv-Q3).
constexpr double kAgeStepS = 60.0;  // SCHED-5: one effective rank per 60 s of waiting
constexpr int kAgeCap = 3;          // SCHED-5: at most +3
constexpr int kRankCap = 9;         // SCHED-5: capped at 9

// Anti-thrash (D-032/rv-Q3; SCHED-9): a displaced conversation that resumed gets this much
// decoding before it can be displaced again.
constexpr double kResumeGraceS = 30.0;

// Shares (SCHED-6, D-018/r2-Q1): w(r) = 2^((r-5)/2) - rank 5 = 1, rank 9 = 4, rank 1 = 0.25.
// Rank 0 is idle-only and its weight is unused (ARCH 7 RankPolicy).  The draft-token budget per
// step splits by w(base rank) times the controller-proposed width; prompt-read slices go to the
// higher rank first.
constexpr double kRankWeight[kRankCount] = {
    0.1767766952966369,   // r=0 (idle only - unused)
    0.25,                 // r=1
    0.3535533905932738,   // r=2
    0.5,                  // r=3
    0.7071067811865476,   // r=4
    1.0,                  // r=5
    1.4142135623730951,   // r=6
    2.0,                  // r=7
    2.8284271247461903,   // r=8
    4.0,                  // r=9
};

// answer_reserve, cells, per family (D-001: "answer_reserve 32K, compiled per family"; ARCH 3
// ModelSpec.answer_reserve).  A claim is min(max_context, prompt + min(max_new, answer_reserve))
// cells, grown in answer_reserve steps (ARCH 5.4).  The families are ARCH 17's.
struct FamilyAnswerReserve { const char* family; int64_t cells; };
constexpr FamilyAnswerReserve kAnswerReserve[] = {
    {"qfn", 32768},
    {"ds4", 32768},
    {"ernie", 32768},
    {"glm", 32768},
    {"mm3", 32768},
    {"hy4", 32768},
    {"ik2", 32768},
    {"ling", 32768},
};

// recent_s, seconds - ONE compiled value for all families (D-027/r2-Q10; SPEC MEM-7).  It splits
// the give-way table's idle ranks: (3) idle longer than recent_s, (6) finished a turn within
// recent_s (an agent between tool calls) (ARCH 5.3).  120 s is DS4's elastic hold folded in
// (src/ds4/ds4_main.cpp, SAGUARO_DS4_ELASTIC_HOLD_S's default 120.0; D-027: "DS4's 120 s folds
// in"; D-002's "~60 s" window is superseded by D-027) until the P0 agent-gap measurement sets
// the value (PLAN-migration P0 item 6: the rounded p90 of real agent gaps becomes recent_s in a
// DECISIONS entry).  saguaro_return_after_give_total counts a conversation that returns within
// 2 x recent_s after its VRAM gave way (MEM-7).
constexpr double kRecentS = 120.0;

// The old FairLock classes map onto ranks (D-018/r2-Q1, D-035/rv-Q6).  A client may request a
// lower rank than its principal's, never higher (D-035).
struct LegacyClassRank { const char* legacy; int rank; };
constexpr LegacyClassRank kLegacyClassRanks[] = {
    {"low", 2},
    {"normal", 5},
    {"high", 8},
};

// The give-way order (SPEC MEM-7, D-002) - the compiled table the broker gives through, first to
// last.  The order is pinned by tools/test_gen_tuning_table.py; changing it needs Ken (D-002).
// Ranks 3 and 6 split the idle conversations by recent_s (ARCH 5.3).  Cost only breaks ties
// inside a rank (MEM-7); one log line per give: mem.give{from_owner, bytes, for_conv, rank}
// (ARCH 5.3).  Write rule: RAM copies not yet on disk are written first, then count as (1).
// Between encodes the vision loan's memory is back with its lender and counts in (7); during an
// encode it is the MEM-5 exception (D-031/rv-Q2).  Steps (8) and (9) pause rather than give
// (SCHED-9, SCHED-9a; D-030, D-032).
struct GiveWayStep { int rank; const char* id; const char* what; };
constexpr GiveWayStep kGiveWayOrder[] = {
    {1, "saved_ram_copies", "RAM copies of conversations already saved to disk"},
    {2, "page_cache", "page cache of weight files"},
    {3, "idle_vram_old", "VRAM of conversations idle longer than recent_s, moved to RAM"},
    {4, "ple_rows", "PLE rows"},
    {5, "expert_ram_tier", "expert RAM tier, coldest first"},
    {6, "idle_vram_recent", "VRAM of conversations that finished a turn within "
                            "recent_s (an agent between tool calls), moved to RAM"},
    {7, "expert_vram_cache", "expert VRAM cache, coldest first, down to the staging ring"},
    {8, "lower_rank_pause", "running conversations of lower BASE rank are paused (SCHED-9)"},
    {9, "deadlock_break", "the equal-rank deadlock break (SCHED-9a)"},
};

// ---- per-arch rows (CFG-5; ARCH 4, 4.1) ----

// The capability classes - the table's row keys.  Capabilities are declared per class and never
// inherited; the parent link carries TUNING values only (CFG-5).  An unknown newer card uses the
// generic PTX/LLVM-IR path of its nearest older class, never an "a" kernel, and says so once
// (CFG-5).
constexpr const char* kArchClasses[] = {
    "nv.c60",            // sm_60
    "nv.c61",            // sm_61/62
    "nv.c70",            // sm_70/72
    "nv.c75",            // sm_75
    "nv.c80",            // sm_80/86/87
    "nv.c89",            // sm_89
    "nv.c90a",           // sm_90a
    "nv.c100a",          // sm_100a/103a
    "nv.c120",           // sm_120/121
    "amd.gcn5",          // gfx900/906
    "amd.cdna",          // gfx908/90a/94x
    "amd.rdna2",         // gfx103x
    "amd.rdna3",         // gfx110x
    "amd.rdna35",        // gfx115x
    "amd.rdna4",         // gfx120x
    "apple7",            // M1
    "apple8",            // M2
    "apple9",            // M3/M4
    "x86.avx1",
    "x86.avx2",
    "x86.avx512",
    "x86.avx512vnni",
    "arm.neon",
    "arm.dotprod",
    "arm.i8mm",
};

// Fields a class does not take from its parent (ARCH 4.1 tuning_cut): sm_61 runs FP16 at 1/64
// rate, so it cuts the FP16 tuning it would otherwise take from sm_60 (CFG-5's example).
struct ArchCut { const char* cls; const char* field; };
constexpr ArchCut kArchCuts[] = {
    {"nv.c61", "fp16"},
};

// Adjusters registered on a class (ARCH 4.1); inert on every other class, and an override naming
// one on the wrong class is a load error (it would be inert).
struct ArchAdjuster { const char* cls; const char* name; };
constexpr ArchAdjuster kArchAdjusters[] = {
    {"nv.c60", "pattn_sm60"},
    {"nv.c61", "expert_grp"},
    {"amd.rdna4", "q8_packed"},
};

// No tuning values yet: the rows' values arrive by the machine profile's calibration (CFG-6,
// `saguaro calibrate`) and reviewed promotion into this table (CFG-6; D-005: "tuned values must
// be real defaults").  The resolve order - override > machine profile > exact arch row > class >
// tuning_parent... > backend generic > generic (ARCH 4.1) - and the row keys (arch or class,
// family, quant, topology class; ARCH 4) land with the resolver (P3).  tuning_abi (CFG-6) waits
// for the kernel-variant ids and the exact-choice field definitions to exist.

}  // namespace saguaro::config
