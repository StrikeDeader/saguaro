// src/serve/read_beat.cpp - the seat of the read-beat unit's library (P4 item 1's sixteenth unit,
// PLAN-p4-unit-16; the map's R72 - serve/'s read-beat): generate.cpp's main() moved the fast lane's read +
// the decode-turn gate's figures to include/saguaro_qfn/serve/read_beat.hpp.
//
// The map's C5 rule: the unit's env reads land here - in the .cpp under src/, never in the include/ header
// (a read that leaves src/ for include/ orphans its NEUTRAL entry in tools/test_repeatable_switches.py -
// unit 9's int-14i lesson, 664148e76).  The three SAGUARO_BATCH_READS_DECODE_* names are read here through
// br_env_ms - the region's own reader, now a file-local function (the lambda's body verbatim) - bounded
// exactly as the base's lambda bounded them; the header declares the three figures + the gate extern (the
// unit-9 extern/definition split, batch_stall.hpp/cpp), because the turn machine that reads them -
// adm_multi_run's br_tick, the map's R73 - stays in generate.cpp's main().
//
// The unit's fl_take is a header-inline template over the state's Slot/Part/Turn parameters: the state
// carries generate.cpp's main()-local BSlot (R51), PfPart (R37) and TurnHold by reference, so the body
// instantiates in generate.cpp's TU - the one that can name those types (REPORT-p4-unit-15.md section 2's
// pattern).  This TU holds no definitions of the unit's functions: it seats the strata_serve library (the
// map's C3/C7 - the second file on unit 15's add_library seat, keep-both; the GPU gate beside strata_mem)
// and the Metal host list (C4 - engines/qfn/metal/CMakeLists.txt), and it compiles the header as a TU of
// its own, proving the header self-contained.
//
// Not CPU-only, like the library it seats: the header reaches <cuda_runtime.h> through admission_parse.hpp's
// prefill.hpp -> session.hpp chain (the coupling REPORT-p4-unit-1.md section 2 names) and through
// ../conv/checkpoint.hpp (unit 10, CUDA-typed), so strata_serve joins the GPU gate and the Metal build
// compiles this seat under metal_compat.

#include "saguaro_qfn/serve/read_beat.hpp"

#include <algorithm>   // std::min (br_dec_share's cap - the base's 0.9)
#include <cstdlib>     // std::getenv/std::atof (br_env_ms - the unit's env reads, the map's C5)

namespace {
// The region's own reader (generate.cpp's br_env_ms lambda - the body verbatim): an env read, bounded at 0.
// File-local: its only callers are the three figures below (the map's C5 keeps the reads in this .cpp).
double br_env_ms(const char* k, double d) {
    const char* v = std::getenv(k);
    return std::max(0.0, v != nullptr ? std::atof(v) : d);
}
}  // namespace

namespace strata::serve {
// The map's C5 reads: the three SAGUARO_BATCH_READS_DECODE_* names, with the base's bounds (SHARE capped at
// 0.9, the defaults 4000/10000 ms).  Extern in the header (the turn machine that reads them stays in
// generate.cpp's main()); the base's `static` block statics become namespace-scope definitions - the same
// one-instance, dynamic-initialisation semantics (REPORT-p4-unit-16.md's disclosed seam).
const double br_dec_share = std::min(0.9, br_env_ms("SAGUARO_BATCH_READS_DECODE_SHARE", 0.3));
const double br_dec_max_ms = br_env_ms("SAGUARO_BATCH_READS_DECODE_MAX_MS", 4000.0);
const double br_dec_drain_ms = br_env_ms("SAGUARO_BATCH_READS_DECODE_DRAIN_MS", 10000.0);
strata::program::BrGate br_gate;   // live/turn/holds, parked-stage count; signalled, not polled (B1)
}  // namespace strata::serve