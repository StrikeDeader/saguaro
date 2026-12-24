// include/saguaro_qfn/spec/draft_glue.hpp - the drafting glue that lived in generate.cpp's file scope (P4 item 1's first
// unit: the spec/ slice no P3 job touches and that needs no GPU - the map's R04 and R11).
//
// Moved VERBATIM from engines/qfn/src/program/generate.cpp (PLAN-p4-unit-1; ref/ARCH-saguaro.md section 8's spec/
// unit): the DFlash2 drafter's "could not be set up, the MTP drafts instead" note, and the --lookup-chain
// draft-source helpers.  generate.cpp includes this and calls through; nothing here reads a device, an env or a
// clock, so the unit test runs on the CPU alone.
#pragma once

#include "saguaro_qfn/spec/suffix_drafter.hpp"   // chain_tail reads the suffix drafter's history

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::spec {

/// The DFlash2 drafter's "could not be set up, the MTP drafts instead" line, given the load/bind/prepare error: the
/// Flash-Next pack's VRAM figures, or the Qwen4 pack's (smaller - RadixArk's 405 MiB as Q4_0, 222 MiB with the Q4_0
/// selector, the K/V ring 21 MiB, the block buffers scaling with the smaller widths).  geo::kQwen4 is set at load
/// (select_geometry_for_file), before any drafter loads.  Printed with "%s", so the percent signs are literal.
std::string df2_vram_note(const std::string& e);

/// --lookup-chain: the context's last tokens for the draft sources (at most 64), the MTP's pending drafts last
int chain_tail(const SuffixDrafter& sfx, const int32_t* pending, int n_pending, std::vector<int32_t>& tail);

/// --lookup-chain: the registered extra draft sources (saguaro_qfn/spec/draft_source.hpp) see the committed context too
void extra_sources_reset();
void extra_sources_append(const int32_t* t, size_t n);

}  // namespace strata::spec