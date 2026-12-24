// src/ds4/ds4_arch_defaults.hpp - the per-architecture defaults tables of DS4's exact speed switches
// (PLAN-ds4-arch-tables.md, Brief 2 of ref/REPORT-ds4-qfn-ideas.md; the shape is QFN's
// engines/qfn/src/core/nv_defaults.cpp + arch_defaults.cpp).
//
// A table per architecture the engine owns a box of - sm_61 (Tesla P40), sm_75 (Tesla T4, the EP box) and
// gfx12 (RDNA4, the RX 9070 XT).  QFN's admission rule, quoted from its nv_defaults.hpp: a switch is in a
// table only when its token ids equal the default's AND it was faster on that architecture; each member is
// droppable with NAME=0 and the user's setting always wins (apply skips what is set, whatever it is).  One
// off-switch per arch:
//
//   SAGUARO_DS4_SM61_DEFAULTS=0    turns the sm_61 table off
//   SAGUARO_DS4_SM75_DEFAULTS=0    turns the sm_75 table off
//   SAGUARO_DS4_GFX12_DEFAULTS=0   turns the gfx12 table off
//
// The tables ship EMPTY today: every DS4 switch candidate in the tree is either already the shipped default
// (the indexer's int8 TC on gfx11, SAGUARO_DS4_ATTN_V7 on 7.x, SAGUARO_DS4_ATTN_WMMA on gfx11 / gfx12),
// documented answer-changing in the last bits (the int8-TC indexer family - KL 0.0151 accepted, not
// byte-identical; SAGUARO_DS4_ATTN_V7_T4, v7's tensor-core sums against the packed kernel's FP32 per row),
// or byte-identical by its load-time check but unmeasured for speed per arch (the launch-fusion family,
// SAGUARO_DS4_ROUTE_FUSE and neighbours).  Which members are measured-exact per arch is the manager's card
// task (open question 3 of ref/REPORT-ds4-qfn-ideas.md); the keys exist so that load has one switch to
// measure into and one to turn the result off with - QFN's sm_61 table's own story while p40_sweep.sh fills
// it.  While a table is empty its off-switch changes nothing either way.
//
// Applied once at start (ds4_main.cpp, before the model's load reads any switch), and only when every
// visible device has the same architecture - a mixed box keeps the old defaults.  Pure host code: no CUDA,
// no HIP, buildable and testable off card (tests/ds4_arch_defaults_test.cpp).
#pragma once

#include <string>
#include <utility>
#include <vector>

namespace maya::ds4 {

/// The environment settings that are the defaults of a CUDA card with compute capability major.minor (raw,
/// as the driver reports it); empty for every other card and when the card's off switch is 0.
std::vector<std::pair<std::string, std::string>> ds4_default_env(int major, int minor);

/// The same for an AMD card by its gcnArchName ("gfx1201", or "gfx1201:sramecc-:xnack-" with the feature
/// suffix); empty for every other name (nullptr and "" included) and when its off switch is 0.
std::vector<std::pair<std::string, std::string>> ds4_default_env(const char* gcn_arch);

/// Sets `ds4_default_env(major, minor)` in this process's environment where the user has not set the
/// variable (their setting wins, whatever it is), prints one line to stderr when it set anything, and
/// returns the names it set.
std::vector<std::string> apply_ds4_defaults(int major, int minor);

/// The same for an AMD card by its gcnArchName.
std::vector<std::string> apply_ds4_defaults(const char* gcn_arch);

}  // namespace maya::ds4