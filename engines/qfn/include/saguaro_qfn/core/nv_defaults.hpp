// saguaro_qfn/core/nv_defaults.hpp - the per-architecture defaults of switches that are faster or equal on the card and stay within
// the output's rounding spread on NVIDIA sm_86, sm_75, sm_60 and sm_61.
//
// 148-nv measured every switch of the 0.1.45 bit-exact ON set, one at a time and in the stacked set, on an RTX 3060, an RTX A4000
// (sm_86) and a Tesla P100 (sm_60) (5+ interleaved pairs of fresh engines, noise arm, equal expert-cache slots; notes-148-nv.md).
// A switch is in a table only when it is faster or equal on that architecture AND its output stays within the rounding spread: the
// KL against the default's is within the run-to-run / re-ordering noise, not necessarily bit-identical, and Q8_0 is exact.  The
// identity gate (10 prompts + exact_pp 4K/20K, fixed flags) is IDENTICAL with the whole table on (every member measured so far is
// bit-exact).  Switches that hang, lost speed, or move the output beyond the rounding spread - or move Q8_0 off exact - on a card
// (SAGUARO_EXCHANGE_ROTATE, SAGUARO_PCIE_BALANCE, SAGUARO_QSA_WARP, ...) are not in any table.
//
//   SAGUARO_SM86_PERF=0   turns the sm_86 table off (cards of compute capability 8.6: RTX 3050-3090, RTX A2000-A6000)
//   SAGUARO_SM60_PERF=0  turns the sm_60 table off (Pascal GP100: Tesla P100)
//   SAGUARO_SM75_STACK=0  turns the sm_75 table off (Turing: Tesla T4, RTX 20).  ON by default since K1: the live 4x T4
//       box has run it through its config's env since 0.1.45 and every member is exact; its per-card A/B stays open
//       (members dropped with NAME=0).
//   SAGUARO_SM61_DEFAULTS=0  turns the sm_61 table off (Pascal GP102: Tesla P40, GTX 10).  The table (runtime/tuning/
//       qfn.toml's sm_61 row) holds SAGUARO_PATTN_SM60 and SAGUARO_DENSE_F32 (measured on a P40), the staged /
//       decode-once expert family SAGUARO_KQ_SPLIT and SAGUARO_EXPERT_V2K (bitwise the per-entry kernels, the
//       combined P40 A/B owed), and SAGUARO_SM61_EXPERT_GRP, SAGUARO_TSUM and SAGUARO_SIDE_MIXER (1.3.10-1.3.13;
//       the row's comments carry each one's measurements).  The sm_75 table's third expert row SAGUARO_SM75_Q8ROWS1
//       left this table in 1.3.11 - the P40 Q8_0 A/B has it off at +1.1 to +3.3 % writing - and is opt-in on sm_6x
//       again; the P40 sweep (tools/card_tests/p40_sweep.sh) measures the further candidates into it and the
//       start-up line names what was set.
//
// A switch the user set (to anything, including 0) is never overridden.  Applied once at start, before any engine code reads its
// switches; the table is used only when every visible CUDA device has the same compute capability.
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// The environment settings that are the defaults of a card with compute capability major.minor (raw, as the driver reports it);
/// empty for every other card and when its off switch is 0.
std::vector<std::pair<std::string, std::string>> nv_default_env(int major, int minor);

/// Sets `nv_default_env(major, minor)` in this process's environment where the user has not set the variable, prints one line to
/// stderr when it set anything, and returns the names it set.
std::vector<std::string> apply_nv_defaults(int major, int minor);

}  // namespace strata::core

namespace strata::core {

/// dflash2-kern: the speculative runs' faster start-up adaptation of the expert tier (opt-in on sm_86 with SAGUARO_SPEC_ADAPT_SM86=1 since owner round 9; SAGUARO_SPEC_ADAPT_EVERY / _WARM, read by
/// generate.cpp): sm_86 only (z440 A4000 Q2_0; the P100 is opt-in through the two variables, notes-dflash2-kern.md).  Not part of
/// the exact table above: the residency it changes decides which experts the GPU rounds, as the adaptive tier always does.  The user's
/// own settings and the cards' off switches (SAGUARO_SM86_PERF=0) is kept.
void apply_spec_adapt_default(int major, int minor);

}  // namespace strata::core
