// src/serve/admission_parse.cpp - the seat of the serve/ unit's library (P4 item 1's fifteenth unit,
// PLAN-p4-unit-15; the map's R67 - serve/'s line parse): generate.cpp's main() moved the admission parse to
// include/saguaro_qfn/serve/admission_parse.hpp.
//
// The unit's twelve functions are header-inline templates over the state's Slot/Part parameters: the state
// carries generate.cpp's main()-local BSlot (R51) and PfPart (R37's construction) by reference, so the bodies
// instantiate in generate.cpp's TU - the one that can name those types (a separate TU cannot, and an explicit
// instantiation there could not name them either; REPORT-p4-unit-15.md section 2).  This TU therefore holds no
// definitions of its own: it seats the strata_serve library (the map's C3 - engines/qfn/CMakeLists.txt, the
// GPU gate beside strata_mem, the strata link line) and the Metal host list (C4 - engines/qfn/metal/
// CMakeLists.txt), and it compiles the header as a TU of its own, proving the header self-contained.
//
// Not CPU-only, like the code it seats: the header's bodies call Prefill::set_cpu_pool, whose header reaches
// <cuda_runtime.h> (prefill.hpp -> session.hpp - the coupling REPORT-p4-unit-1.md section 2 names), so this
// TU joins the GPU gate and the Metal build compiles it under metal_compat.

#include "saguaro_qfn/serve/admission_parse.hpp"