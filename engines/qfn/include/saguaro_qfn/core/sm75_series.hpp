// saguaro_qfn/core/sm75_series.hpp - the Turing (RTX 20, compute capability 7.5) kernel series: ON by default on a 7.5 card.
//
// The Turing kernels of PRs #2069-#2072, #2081, #2091-#2093, #2145-#2146, #2220-#2223, #1821 were measured on one RTX
// 2080 Ti (and a CMP 50HX) and are bitwise equal to the kernels they replace.  The live 4x Tesla T4 box has run the
// series through its config's env since 0.1.45 (the stack that made Q4 ~4x / Q8 ~3.7x llama.cpp, DIVERGENCE.md 1), so
// on a compute capability 7.5 card they are ON UNLESS ASKED OFF - the same rule sm120_series.hpp set for Blackwell:
//
//   SAGUARO_SM75_PERF=0   turns every bitwise Turing kernel of the series off on a compute capability 7.5 card.
//
// Each kernel keeps the author's own switch, which wins over SAGUARO_SM75_PERF in both directions (=0 off, =1 on, on any
// card where the PR said so for tests).  Nothing here changes a card that is not a 7.5: the check is the card's compute
// capability (SAGUARO_EMULATE_CC=75 counts, so a 75-virtual build on an sm_86 card runs the series by default too - a
// test comparing that build against the real default sets SAGUARO_SM75_PERF=0).
//
// The numerics-changing Turing options are NOT part of this switch and keep their own explicit opt-ins:
//   SAGUARO_SELECT_SIMT=1|2 (FP32 tiled block scorer), SAGUARO_PA_V2T=1 (v2 prompt attention), SAGUARO_PF_FUSED_SM75=1
//   (fused int8 prompt experts), SAGUARO_BF16_TC=1 (FP16 tensor-core projections).
#pragma once

#include "saguaro_qfn/core/emulate.hpp"

#include <cstdlib>

namespace strata {

/// SAGUARO_SM75_PERF (read once): unset or anything but "0" = on (a 7.5 card takes the series by default)
inline bool sm75_series() {
    static const bool on = [] {
        const char* e = std::getenv("SAGUARO_SM75_PERF");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

/// the device (raw cudaDevAttrComputeCapabilityMajor / Minor) is a Turing card, or emulates one (SAGUARO_EMULATE_CC=75)
inline bool is_sm75(int major, int minor) { return cc_major_of(major) == 7 && cc_minor_of(minor) == 5; }

/// the default of a bitwise Turing kernel switch: on for a Turing card unless SAGUARO_SM75_PERF=0
inline bool sm75_default(int major, int minor) { return is_sm75(major, minor) && sm75_series(); }

/// a Turing switch with its own variable: `name` set means 0 off / anything else on (Turing only); unset follows the series
inline bool sm75_switch(const char* name, int major, int minor) {
    if (!is_sm75(major, minor)) return false;
    const char* v = std::getenv(name);
    return v != nullptr ? std::atoi(v) != 0 : sm75_series();
}

}  // namespace strata
